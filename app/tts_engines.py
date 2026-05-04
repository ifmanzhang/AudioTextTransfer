from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from app import config


class TTSEngine(BaseModel):
    id: str
    label: str
    default_voice_id: str
    description: str
    family: str = "installed"
    status: str = "installed"
    supports_sampling: bool = False
    supports_speed: bool = False
    supports_token_budget: bool = False
    model_path: str = ""


def _has_piper_voice(name: str) -> bool:
    model = config.PIPER_MODEL_DIR / name / f"{name}.onnx"
    model_config = config.PIPER_MODEL_DIR / name / f"{name}.onnx.json"
    return model.exists() and model_config.exists()


def _piper_status() -> str:
    return "installed" if _has_piper_voice("zh_CN-huayan-medium") or _has_piper_voice("en_US-lessac-medium") else "missing"


def _path_status(path: Path) -> str:
    return "installed" if path.exists() else "missing"


def _worker_status(engine_id: str) -> str:
    for suffix in [".cmd", ".bat", ".ps1", ".py"]:
        if (config.WORKER_DIR / f"{engine_id}{suffix}").exists():
            return "installed"
    return "missing"


TTS_ENGINES: list[TTSEngine] = [
    TTSEngine(
        id="sherpa_kokoro_v1_1",
        label="sherpa-onnx Kokoro multi-lang v1.1",
        default_voice_id="kokoro_zf_001",
        description="Middle-ground local CPU TTS with Chinese/English and many preset voices.",
        family="fixed-speaker",
        status=_path_status(config.KOKORO_TTS_MODEL_DIR),
        supports_speed=True,
        model_path=str(config.KOKORO_TTS_MODEL_DIR),
    ),
    TTSEngine(
        id="sherpa_vits_melo",
        label="sherpa-onnx VITS/MeloTTS zh_en",
        default_voice_id="vits_melo_zh_en",
        description="Very fast local CPU TTS. Lower quality, one voice.",
        family="fixed-speaker",
        status=_path_status(config.SHERPA_TTS_MODEL_DIR),
        supports_speed=True,
        model_path=str(config.SHERPA_TTS_MODEL_DIR),
    ),
    TTSEngine(
        id="piper_tts",
        label="Piper VITS/ONNX local voices",
        default_voice_id="piper_zh_huayan_medium",
        description="Fixed-speaker Piper voices. Good stability baseline for short-sentence streaming.",
        family="fixed-speaker",
        status=_piper_status(),
        supports_speed=True,
        model_path=str(config.PIPER_MODEL_DIR),
    ),
    TTSEngine(
        id="chatterbox_turbo",
        label="Chatterbox-Turbo",
        default_voice_id="chatterbox_default",
        description="Candidate low-latency voice cloning TTS model. Registry entry only until worker/env is installed.",
        family="candidate",
        status=_worker_status("chatterbox_turbo"),
    ),
    TTSEngine(
        id="voxcpm2",
        label="VoxCPM2",
        default_voice_id="voxcpm2_default",
        description="Candidate multilingual streaming TTS model. Registry entry only until worker/env is installed.",
        family="candidate",
        status=_worker_status("voxcpm2"),
    ),
    TTSEngine(
        id="cosyvoice3_0_5b",
        label="Fun-CosyVoice3-0.5B-2512",
        default_voice_id="cosyvoice3_default",
        description="Candidate CosyVoice3 streaming TTS model. Registry entry only until separate env is installed.",
        family="candidate",
        status=_worker_status("cosyvoice3_0_5b"),
    ),
    TTSEngine(
        id="qwen3_tts",
        label="Qwen3-TTS-12Hz-0.6B-CustomVoice",
        default_voice_id="Vivian",
        description="Official Qwen3-TTS package. High quality, slow on this Windows setup.",
        family="generative",
        status="installed",
    ),
    TTSEngine(
        id="faster_qwen3_tts",
        label="faster-qwen3-tts 0.6B CustomVoice",
        default_voice_id="Vivian",
        description="CUDA graph accelerated Qwen3-TTS backend. Experimental but promising.",
        family="generative",
        status="installed",
        supports_sampling=True,
        supports_token_budget=True,
    ),
    TTSEngine(
        id="cosyvoice2_0_5b",
        label="CosyVoice2-0.5B",
        default_voice_id="cosyvoice2_default",
        description="Optional CosyVoice backend. Requires the official CosyVoice repo and model files.",
        family="generative",
        status=_path_status(config.COSYVOICE_MODEL_DIR),
        model_path=str(config.COSYVOICE_MODEL_DIR),
    ),
]


def get_tts_engine(engine_id: str) -> TTSEngine:
    for engine in TTS_ENGINES:
        if engine.id == engine_id:
            return engine
    raise KeyError(engine_id)
