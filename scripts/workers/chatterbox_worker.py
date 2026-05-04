from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torchaudio as ta


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT / "runtime" / "vendors" / "CosyVoice" / "asset" / "zero_shot_prompt.wav"
NUMBA_CACHE = ROOT / "runtime" / "cache" / "numba-chatterbox"

os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE))
NUMBA_CACHE.mkdir(parents=True, exist_ok=True)

_turbo_model = None
_multilingual_model = None


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _language_id(language: str, text: str) -> str:
    normalized = (language or "auto").lower()
    if normalized in {"zh", "cn", "chinese"}:
        return "zh"
    if normalized in {"en", "english"}:
        return "en"
    return "zh" if any("\u4e00" <= char <= "\u9fff" for char in text) else "en"


def _reference_path(payload: dict) -> str:
    instruct = (payload.get("instruct") or "").strip()
    if instruct.lower().startswith("ref="):
        candidate = Path(instruct[4:].strip().strip('"'))
        if candidate.exists():
            return str(candidate)
    if DEFAULT_REFERENCE.exists():
        return str(DEFAULT_REFERENCE)
    raise RuntimeError(f"Reference audio is missing: {DEFAULT_REFERENCE}")


def _load_turbo():
    global _turbo_model
    if _turbo_model is None:
        with contextlib.redirect_stdout(sys.stderr):
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            _turbo_model = ChatterboxTurboTTS.from_pretrained(device=str(_device()))
    return _turbo_model


def _load_multilingual():
    global _multilingual_model
    if _multilingual_model is None:
        with contextlib.redirect_stdout(sys.stderr):
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            _multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=_device())
    return _multilingual_model


def synthesize(payload: dict) -> dict:
    text = (payload.get("text") or "").strip()
    if not text:
        raise RuntimeError("Empty text")

    output_path = Path(payload["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    language_id = _language_id(payload.get("language", "auto"), text)
    reference_path = _reference_path(payload)

    start = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        if language_id == "en":
            model = _load_turbo()
            wav = model.generate(
                text,
                audio_prompt_path=reference_path,
                exaggeration=0.0,
                cfg_weight=0.0,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
            )
            sample_rate = model.sr
        else:
            model = _load_multilingual()
            wav = model.generate(
                text,
                language_id=language_id,
                audio_prompt_path=reference_path,
                exaggeration=0.45,
                cfg_weight=0.35,
                temperature=0.65,
                top_p=0.95,
                repetition_penalty=2.0,
            )
            sample_rate = model.sr

    wav = wav.detach().cpu()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    ta.save(str(output_path), wav, sample_rate)
    return {
        "ok": True,
        "engine": "chatterbox_turbo",
        "language_id": language_id,
        "reference_path": reference_path,
        "seconds": round(time.perf_counter() - start, 3),
    }


def _handle(payload: dict) -> None:
    try:
        result = synthesize(payload)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)


def main() -> int:
    first = sys.stdin.readline()
    if not first:
        return 0
    _handle(json.loads(first))
    for line in sys.stdin:
        line = line.strip()
        if line:
            _handle(json.loads(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
