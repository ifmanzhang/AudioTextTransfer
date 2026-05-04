from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT / "runtime" / "vendors" / "CosyVoice" / "asset" / "zero_shot_prompt.wav"
NUMBA_CACHE = ROOT / "runtime" / "cache" / "numba-voxcpm2"

os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE))
NUMBA_CACHE.mkdir(parents=True, exist_ok=True)

_model = None


def _load_model():
    global _model
    if _model is None:
        with contextlib.redirect_stdout(sys.stderr):
            from voxcpm import VoxCPM

            _model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    return _model


def _reference_path(payload: dict) -> str | None:
    instruct = (payload.get("instruct") or "").strip()
    if instruct.lower().startswith("ref="):
        candidate = Path(instruct[4:].strip().strip('"'))
        if candidate.exists():
            return str(candidate)
    if DEFAULT_REFERENCE.exists():
        return str(DEFAULT_REFERENCE)
    return None


def synthesize(payload: dict) -> dict:
    text = (payload.get("text") or "").strip()
    if not text:
        raise RuntimeError("Empty text")

    output_path = Path(payload["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path = _reference_path(payload)
    model = _load_model()

    start = time.perf_counter()
    kwargs = {
        "text": text,
        "cfg_value": 2.0,
        "inference_timesteps": 10,
    }
    if reference_path:
        kwargs["reference_wav_path"] = reference_path

    with contextlib.redirect_stdout(sys.stderr):
        wav = model.generate(**kwargs)
    sample_rate = int(model.tts_model.sample_rate)
    sf.write(output_path, wav, sample_rate)
    return {
        "ok": True,
        "engine": "voxcpm2",
        "reference_path": reference_path or "",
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
