from __future__ import annotations

import threading
import subprocess
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from app import config
from app.voice_profiles import VoiceProfile


Language = Literal["auto", "zh", "en", "yue", "ja", "ko", "Chinese", "English"]


class SenseVoiceService:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            from funasr import AutoModel

            self._model = AutoModel(
                model=config.SENSEVOICE_MODEL,
                trust_remote_code=True,
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device=config.SENSEVOICE_DEVICE,
            )
            return self._model

    def transcribe(self, audio_path: Path, language: str = "auto") -> str:
        model = self._load()
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        result = model.generate(
            input=str(audio_path),
            cache={},
            language=language,
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        if not result:
            return ""
        return rich_transcription_postprocess(result[0].get("text", ""))


class QwenTTSService:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _dtype(self):
        import torch

        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(config.QWEN_TTS_DTYPE, torch.bfloat16)

    def _load(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            from qwen_tts import Qwen3TTSModel

            self._model = Qwen3TTSModel.from_pretrained(
                config.QWEN_TTS_MODEL,
                device_map=config.QWEN_TTS_DEVICE,
                dtype=self._dtype(),
                attn_implementation=config.QWEN_TTS_ATTENTION,
            )
            return self._model

    def release(self) -> None:
        with self._lock:
            self._model = None

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        language: str = "auto",
        instruct: str = "",
    ) -> tuple[Path, int, float]:
        model = self._load()
        qwen_language = _to_qwen_language(language)

        wavs, sample_rate = model.generate_custom_voice(
            text=text,
            language=qwen_language,
            speaker=voice.speaker,
            instruct=instruct or "",
        )
        wav = np.asarray(wavs[0])
        if _is_suspiciously_short(text, wav, sample_rate):
            wavs, sample_rate = model.generate_custom_voice(
                text=text,
                language=qwen_language,
                speaker=voice.speaker,
                instruct="",
            )
            wav = np.asarray(wavs[0])
        sf.write(output_path, wav, sample_rate)
        duration = float(len(wav) / sample_rate) if sample_rate else 0.0
        return output_path, int(sample_rate), duration


class SherpaFastTTSService:
    def __init__(self) -> None:
        self._tts = None
        self._lock = threading.Lock()

    def _load(self):
        if self._tts is not None:
            return self._tts

        with self._lock:
            if self._tts is not None:
                return self._tts

            import sherpa_onnx

            model_dir = config.SHERPA_TTS_MODEL_DIR
            tts_config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_dir / "model.onnx"),
                        lexicon=str(model_dir / "lexicon.txt"),
                        tokens=str(model_dir / "tokens.txt"),
                    ),
                    num_threads=config.SHERPA_TTS_NUM_THREADS,
                    provider="cpu",
                ),
                rule_fsts=",".join(
                    [
                        str(model_dir / "phone.fst"),
                        str(model_dir / "date.fst"),
                        str(model_dir / "number.fst"),
                    ]
                ),
                max_num_sentences=1,
                silence_scale=0.2,
            )
            if not tts_config.validate():
                raise RuntimeError(f"Invalid sherpa-onnx TTS config: {model_dir}")
            self._tts = sherpa_onnx.OfflineTts(tts_config)
            return self._tts

    def release(self) -> None:
        with self._lock:
            self._tts = None

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        speed: float = 1.0,
    ) -> tuple[Path, int, float]:
        tts = self._load()
        try:
            sid = int(voice.speaker)
        except ValueError:
            sid = 0
        audio = tts.generate(text, sid=sid, speed=speed)
        sf.write(output_path, audio.samples, audio.sample_rate)
        duration = float(len(audio.samples) / audio.sample_rate)
        return output_path, int(audio.sample_rate), duration


class SherpaKokoroTTSService:
    def __init__(self) -> None:
        self._tts = None
        self._lock = threading.Lock()

    def _load(self):
        if self._tts is not None:
            return self._tts

        with self._lock:
            if self._tts is not None:
                return self._tts

            import sherpa_onnx

            model_dir = config.KOKORO_TTS_MODEL_DIR
            tts_config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=str(model_dir / "model.onnx"),
                        voices=str(model_dir / "voices.bin"),
                        tokens=str(model_dir / "tokens.txt"),
                        data_dir=str(model_dir / "espeak-ng-data"),
                        lexicon=",".join(
                            [
                                str(model_dir / "lexicon-us-en.txt"),
                                str(model_dir / "lexicon-zh.txt"),
                            ]
                        ),
                    ),
                    num_threads=config.SHERPA_TTS_NUM_THREADS,
                    provider="cpu",
                ),
                rule_fsts=",".join(
                    [
                        str(model_dir / "phone-zh.fst"),
                        str(model_dir / "date-zh.fst"),
                        str(model_dir / "number-zh.fst"),
                    ]
                ),
                max_num_sentences=1,
                silence_scale=0.2,
            )
            if not tts_config.validate():
                raise RuntimeError(f"Invalid Kokoro TTS config: {model_dir}")
            self._tts = sherpa_onnx.OfflineTts(tts_config)
            return self._tts

    def release(self) -> None:
        with self._lock:
            self._tts = None

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        speed: float = 1.0,
    ) -> tuple[Path, int, float]:
        tts = self._load()
        try:
            sid = int(voice.speaker)
        except ValueError:
            sid = 3
        audio = tts.generate(text, sid=sid, speed=speed)
        sf.write(output_path, audio.samples, audio.sample_rate)
        duration = float(len(audio.samples) / audio.sample_rate)
        return output_path, int(audio.sample_rate), duration


class FasterQwenTTSService:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def _dtype(self):
        import torch

        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(config.QWEN_TTS_DTYPE, torch.bfloat16)

    def _load(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            from faster_qwen3_tts import FasterQwen3TTS

            self._model = FasterQwen3TTS.from_pretrained(
                str(config.QWEN_TTS_MODEL),
                device=config.QWEN_TTS_DEVICE,
                dtype=self._dtype(),
                attn_implementation=config.QWEN_TTS_ATTENTION,
            )
            return self._model

    def release(self) -> None:
        with self._lock:
            self._model = None

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        language: str = "auto",
        instruct: str = "",
        max_new_tokens: int = 2048,
        min_new_tokens: int = 2,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        do_sample: bool = True,
        repetition_penalty: float = 1.05,
    ) -> tuple[Path, int, float]:
        model = self._load()
        qwen_language = _to_qwen_language(language)
        with self._infer_lock:
            wavs, sample_rate = self._generate(
                model=model,
                text=text,
                qwen_language=qwen_language,
                voice=voice,
                instruct=instruct,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
            )
            wav = np.asarray(wavs[0])
            try:
                wav = _clean_tts_silence(wav, sample_rate)
                if _is_suspiciously_short(text, wav, sample_rate):
                    raise RuntimeError("generated audio is too short")
            except RuntimeError:
                retry_tokens = min(4096, max(max_new_tokens + 48, int(max_new_tokens * 1.6)))
                wavs, sample_rate = self._generate(
                    model=model,
                    text=text,
                    qwen_language=qwen_language,
                    voice=voice,
                    instruct=instruct,
                    max_new_tokens=retry_tokens,
                    min_new_tokens=0,
                    temperature=min(0.25, temperature if temperature > 0 else 0.25),
                    top_k=10,
                    top_p=0.75,
                    do_sample=True,
                    repetition_penalty=max(repetition_penalty, 1.08),
                )
                wav = _clean_tts_silence(np.asarray(wavs[0]), sample_rate)
        sf.write(output_path, wav, sample_rate)
        duration = float(len(wav) / sample_rate) if sample_rate else 0.0
        return output_path, int(sample_rate), duration

    def _generate(
        self,
        model,
        text: str,
        qwen_language: str,
        voice: VoiceProfile,
        instruct: str,
        max_new_tokens: int,
        min_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        do_sample: bool,
        repetition_penalty: float,
    ):
        return model.generate_custom_voice(
            text=text,
            language=qwen_language,
            speaker=voice.speaker,
            instruct=instruct or "",
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
        )


class PiperTTSService:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def _executable(self) -> str:
        if config.PIPER_EXECUTABLE:
            return config.PIPER_EXECUTABLE
        candidates = [
            Path(sys.prefix) / "Scripts" / "piper.exe",
            Path(sys.prefix) / "bin" / "piper",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        return "piper"

    def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        speed: float = 1.0,
    ) -> tuple[Path, int, float]:
        model_name = voice.speaker
        model_path = config.PIPER_MODEL_DIR / model_name / f"{model_name}.onnx"
        model_config = config.PIPER_MODEL_DIR / model_name / f"{model_name}.onnx.json"
        if not model_path.exists() or not model_config.exists():
            raise RuntimeError(f"Piper voice is not installed: {model_name}")

        length_scale = max(0.5, min(2.0, 1.0 / max(speed, 0.1)))
        command = [
            self._executable(),
            "--model",
            str(model_path),
            "--config",
            str(model_config),
            "--output_file",
            str(output_path),
            "--length_scale",
            f"{length_scale:.3f}",
        ]
        with self._lock:
            completed = subprocess.run(
                command,
                input=text,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=120,
            )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"Piper failed: {detail}")
        info = sf.info(output_path)
        return output_path, int(info.samplerate), float(info.duration)


class ExternalWorkerTTSService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: dict[str, subprocess.Popen] = {}

    def _worker_path(self, engine_id: str) -> Path:
        for suffix in [".cmd", ".bat", ".ps1", ".py"]:
            candidate = config.WORKER_DIR / f"{engine_id}{suffix}"
            if candidate.exists():
                return candidate
        raise RuntimeError(f"No external worker installed for {engine_id}")

    def synthesize(
        self,
        engine_id: str,
        text: str,
        voice: VoiceProfile,
        output_path: Path,
        language: str = "auto",
        instruct: str = "",
        speed: float = 1.0,
    ) -> tuple[Path, int, float]:
        import json

        worker = self._worker_path(engine_id)
        payload = {
            "text": text,
            "voice_id": voice.id,
            "speaker": voice.speaker,
            "language": language,
            "instruct": instruct,
            "speed": speed,
            "output_path": str(output_path),
        }
        with self._lock:
            line = self._request(engine_id, worker, json.dumps(payload, ensure_ascii=True))
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            self._stop_process(engine_id)
            raise RuntimeError(f"{engine_id} worker returned non-JSON output: {line[:500]}")
        if not result.get("ok", False):
            self._stop_process(engine_id)
            raise RuntimeError(f"{engine_id} worker failed: {result.get('error', line)}")
        info = sf.info(output_path)
        return output_path, int(info.samplerate), float(info.duration)

    def _command(self, worker: Path) -> list[str]:
        if worker.suffix == ".py":
            return [sys.executable, str(worker)]
        if worker.suffix == ".ps1":
            return ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(worker)]
        return [str(worker)]

    def _start_process(self, engine_id: str, worker: Path) -> subprocess.Popen:
        process = self._processes.get(engine_id)
        if process is not None and process.poll() is None:
            return process
        process = subprocess.Popen(
            self._command(worker),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._processes[engine_id] = process
        return process

    def _stop_process(self, engine_id: str) -> None:
        process = self._processes.pop(engine_id, None)
        if process is None:
            return
        self._kill_process_tree(process)

    def stop_all(self) -> list[int]:
        stopped: list[int] = []
        processes = list(self._processes.items())
        self._processes.clear()
        for _, process in processes:
            if process.poll() is None:
                stopped.append(process.pid)
                self._kill_process_tree(process)
        stopped.extend(self._kill_orphan_workers())
        return stopped

    def _kill_process_tree(self, process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        else:
            process.kill()

    def _kill_orphan_workers(self) -> list[int]:
        if sys.platform != "win32":
            return []
        script = r"""
$patterns = @(
  'scripts\\workers\\chatterbox_worker.py',
  'scripts\\workers\\voxcpm2_worker.py',
  'runtime\\workers\\cosyvoice3_0_5b.py'
)
$killed = @()
Get-CimInstance Win32_Process | Where-Object {
  $cmd = $_.CommandLine
  $cmd -and ($patterns | Where-Object { $cmd -like "*$_*" })
} | ForEach-Object {
  $killed += $_.ProcessId
  Stop-Process -Id $_.ProcessId -Force
}
$killed -join ','
"""
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        output = completed.stdout.strip()
        if not output:
            return []
        return [int(item) for item in output.split(",") if item.strip().isdigit()]

    def _request(self, engine_id: str, worker: Path, payload: str) -> str:
        process = self._start_process(engine_id, worker)
        assert process.stdin is not None
        assert process.stdout is not None
        try:
            process.stdin.write(payload + "\n")
            process.stdin.flush()
        except OSError:
            self._processes.pop(engine_id, None)
            process = self._start_process(engine_id, worker)
            assert process.stdin is not None
            assert process.stdout is not None
            process.stdin.write(payload + "\n")
            process.stdin.flush()

        line = process.stdout.readline().strip()
        if not line:
            self._processes.pop(engine_id, None)
            raise RuntimeError(f"{engine_id} worker exited without output")
        return line


class CosyVoiceTTSService:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if not config.COSYVOICE_REPO_DIR.exists():
                raise RuntimeError(
                    "CosyVoice repo is not installed. Expected "
                    f"{config.COSYVOICE_REPO_DIR}. Clone FunAudioLLM/CosyVoice there."
                )
            if not config.COSYVOICE_MODEL_DIR.exists():
                raise RuntimeError(
                    "CosyVoice2 model is not installed. Expected "
                    f"{config.COSYVOICE_MODEL_DIR}."
                )
            import sys

            matcha_dir = config.COSYVOICE_REPO_DIR / "third_party" / "Matcha-TTS"
            sys.path.insert(0, str(config.COSYVOICE_REPO_DIR))
            sys.path.insert(0, str(matcha_dir))

            from cosyvoice.cli.cosyvoice import AutoModel

            self._model = AutoModel(model_dir=str(config.COSYVOICE_MODEL_DIR))
            return self._model

    def release(self) -> None:
        with self._lock:
            self._model = None

    def synthesize(
        self,
        text: str,
        output_path: Path,
        language: str = "auto",
    ) -> tuple[Path, int, float]:
        model = self._load()
        if not config.COSYVOICE_PROMPT_WAV.exists():
            raise RuntimeError(
                "CosyVoice prompt audio is missing. Expected "
                f"{config.COSYVOICE_PROMPT_WAV}."
            )

        is_english = language.lower() in {"en", "english"} or (
            language.lower() == "auto" and not any("\u4e00" <= char <= "\u9fff" for char in text)
        )
        if is_english and config.COSYVOICE_ENGLISH_PROMPT_WAV.exists():
            chunks = model.inference_zero_shot(
                text,
                config.COSYVOICE_ENGLISH_PROMPT_TEXT,
                str(config.COSYVOICE_ENGLISH_PROMPT_WAV),
                stream=False,
                text_frontend=False,
            )
        elif is_english:
            chunks = model.inference_cross_lingual(
                text,
                str(config.COSYVOICE_PROMPT_WAV),
                stream=False,
                text_frontend=False,
            )
        else:
            chunks = model.inference_zero_shot(
                text,
                config.COSYVOICE_PROMPT_TEXT,
                str(config.COSYVOICE_PROMPT_WAV),
                stream=False,
            )
        speeches = [chunk["tts_speech"] for chunk in chunks]
        if not speeches:
            raise RuntimeError("CosyVoice2 produced no audio chunks")
        import torch

        speech = torch.cat(speeches, dim=1) if len(speeches) > 1 else speeches[0]
        wav = speech.squeeze().detach().cpu().numpy()
        sf.write(output_path, wav, model.sample_rate)
        duration = float(speech.shape[-1] / model.sample_rate)
        return output_path, int(model.sample_rate), duration


def _to_qwen_language(language: str) -> str:
    return {
        "auto": "Auto",
        "zh": "Chinese",
        "en": "English",
        "yue": "Chinese",
        "Chinese": "Chinese",
        "English": "English",
    }.get(language, "Auto")


def _is_suspiciously_short(text: str, wav: np.ndarray, sample_rate: int) -> bool:
    if sample_rate <= 0:
        return True
    duration = len(wav) / sample_rate
    compact_len = len(text.strip())
    if compact_len <= 8:
        return duration < 0.35
    return duration < min(1.2, compact_len * 0.035)


def _clean_tts_silence(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate <= 0:
        raise RuntimeError("invalid sample rate")
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim != 1 or wav.size == 0:
        raise RuntimeError("generated audio is empty")

    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        raise RuntimeError("generated audio is silent")

    frame_size = max(1, int(sample_rate * 0.02))
    frame_count = int(np.ceil(wav.size / frame_size))
    padded = np.pad(wav, (0, frame_count * frame_size - wav.size))
    frames = padded.reshape(frame_count, frame_size)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(8e-4, peak * 0.015)
    voiced = rms > threshold
    if voiced.sum() < max(2, frame_count * 0.01):
        raise RuntimeError("generated audio is mostly silent")

    pad_frames = max(1, int(0.12 / 0.02))
    first = max(0, int(np.argmax(voiced)) - pad_frames)
    last = min(frame_count - 1, len(voiced) - 1 - int(np.argmax(voiced[::-1])) + pad_frames)
    trimmed = frames[first : last + 1]
    trimmed_voiced = voiced[first : last + 1]

    max_silence_frames = max(1, int(0.22 / 0.02))
    chunks: list[np.ndarray] = []
    start = 0
    while start < len(trimmed_voiced):
        state = trimmed_voiced[start]
        end = start + 1
        while end < len(trimmed_voiced) and trimmed_voiced[end] == state:
            end += 1
        run = trimmed[start:end]
        if state or len(run) <= max_silence_frames:
            chunks.append(run.reshape(-1))
        else:
            chunks.append(run[:max_silence_frames].reshape(-1))
        start = end

    cleaned = np.concatenate(chunks) if chunks else wav
    return cleaned[: max(1, min(cleaned.size, wav.size))].astype(np.float32, copy=False)


stt_service = SenseVoiceService()
tts_service = QwenTTSService()
fast_tts_service = SherpaFastTTSService()
kokoro_tts_service = SherpaKokoroTTSService()
faster_qwen_tts_service = FasterQwenTTSService()
piper_tts_service = PiperTTSService()
external_worker_tts_service = ExternalWorkerTTSService()
cosyvoice_tts_service = CosyVoiceTTSService()
