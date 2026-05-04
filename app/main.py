from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.models import (
    cosyvoice_tts_service,
    external_worker_tts_service,
    fast_tts_service,
    faster_qwen_tts_service,
    kokoro_tts_service,
    piper_tts_service,
    stt_service,
    tts_service,
)
from app.tts_engines import TTS_ENGINES, get_tts_engine
from app.voice_profiles import PRESET_VOICES, get_voice_profile


config.ensure_runtime_dirs()

app = FastAPI(title="AudioTextTransfer", version="0.1.0")


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    engine: str = "sherpa_kokoro_v1_1"
    voice_id: str = "kokoro_zf_001"
    language: str = "auto"
    instruct: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    max_new_tokens: int = Field(default=2048, ge=16, le=4096)
    min_new_tokens: int = Field(default=2, ge=0, le=256)
    temperature: float = Field(default=0.9, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=0, le=200)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    do_sample: bool = True
    repetition_penalty: float = Field(default=1.05, ge=0.8, le=2.0)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "stt_model": config.SENSEVOICE_MODEL,
        "tts_model": config.QWEN_TTS_MODEL,
    }


@app.get("/api/voices")
def voices():
    return {"voices": [voice.model_dump() for voice in PRESET_VOICES]}


@app.get("/api/tts-engines")
def tts_engines():
    return {"engines": [engine.model_dump() for engine in TTS_ENGINES]}


@app.post("/api/release")
def release_models() -> dict[str, object]:
    stopped_workers = external_worker_tts_service.stop_all()
    had_inprocess_model = any(
        getattr(service, "_model", None) is not None or getattr(service, "_tts", None) is not None
        for service in (
            tts_service,
            fast_tts_service,
            kokoro_tts_service,
            faster_qwen_tts_service,
            cosyvoice_tts_service,
        )
    )
    for service in (
        tts_service,
        fast_tts_service,
        kokoro_tts_service,
        faster_qwen_tts_service,
        cosyvoice_tts_service,
    ):
        release = getattr(service, "release", None)
        if release is not None:
            release()
    if had_inprocess_model:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
    return {
        "status": "released",
        "stopped_workers": stopped_workers,
        "cleared_inprocess_model": had_inprocess_model,
    }


@app.post("/api/stt")
async def stt(
    audio: UploadFile = File(...),
    language: str = Form("auto"),
) -> dict[str, object]:
    suffix = Path(audio.filename or "audio.webm").suffix or ".webm"
    audio_path = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    started = time.perf_counter()

    with audio_path.open("wb") as handle:
        shutil.copyfileobj(audio.file, handle)

    try:
        text = stt_service.transcribe(audio_path, language=language)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}") from exc

    return {
        "text": text,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@app.post("/api/tts")
def tts(payload: TTSRequest) -> dict[str, object]:
    try:
        voice = get_voice_profile(payload.voice_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail="Unknown voice_id") from exc

    output_path = config.TTS_DIR / f"{uuid.uuid4().hex}.wav"
    started = time.perf_counter()
    try:
        get_tts_engine(payload.engine)
        if payload.engine == "sherpa_vits_melo":
            path, sample_rate, duration = fast_tts_service.synthesize(
                text=payload.text,
                voice=voice,
                output_path=output_path,
                speed=payload.speed,
            )
        elif payload.engine == "sherpa_kokoro_v1_1":
            path, sample_rate, duration = kokoro_tts_service.synthesize(
                text=payload.text,
                voice=voice,
                output_path=output_path,
                speed=payload.speed,
            )
        elif payload.engine == "piper_tts":
            if payload.engine not in voice.engines:
                voice = get_voice_profile("piper_zh_huayan_medium")
            path, sample_rate, duration = piper_tts_service.synthesize(
                text=payload.text,
                voice=voice,
                output_path=output_path,
                speed=payload.speed,
            )
        elif payload.engine == "qwen3_tts":
            if payload.engine not in voice.engines:
                voice = get_voice_profile("Vivian")
            path, sample_rate, duration = tts_service.synthesize(
                text=payload.text,
                voice=voice,
                output_path=output_path,
                language=payload.language,
                instruct=payload.instruct,
            )
        elif payload.engine == "faster_qwen3_tts":
            if payload.engine not in voice.engines:
                voice = get_voice_profile("Vivian")
            path, sample_rate, duration = faster_qwen_tts_service.synthesize(
                text=payload.text,
                voice=voice,
                output_path=output_path,
                language=payload.language,
                instruct=payload.instruct,
                max_new_tokens=payload.max_new_tokens,
                min_new_tokens=payload.min_new_tokens,
                temperature=payload.temperature,
                top_k=payload.top_k,
                top_p=payload.top_p,
                do_sample=payload.do_sample,
                repetition_penalty=payload.repetition_penalty,
            )
        elif payload.engine == "cosyvoice2_0_5b":
            path, sample_rate, duration = cosyvoice_tts_service.synthesize(
                text=payload.text,
                output_path=output_path,
                language=payload.language,
            )
        elif payload.engine in {
            "vibevoice_realtime_0_5b",
            "chatterbox_turbo",
            "voxcpm2",
            "cosyvoice3_0_5b",
        }:
            path, sample_rate, duration = external_worker_tts_service.synthesize(
                engine_id=payload.engine,
                text=payload.text,
                voice=voice,
                output_path=output_path,
                language=payload.language,
                instruct=payload.instruct,
                speed=payload.speed,
            )
        else:
            raise RuntimeError(f"{payload.engine} is registered but no local adapter is installed yet")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    rtf = round((elapsed_ms / 1000) / duration, 3) if duration > 0 else None
    return {
        "audio_url": f"/api/audio/{path.name}",
        "engine": payload.engine,
        "sample_rate": sample_rate,
        "duration_s": round(duration, 3),
        "elapsed_ms": elapsed_ms,
        "rtf": rtf,
        "silence": None,
        "retry": None,
        "content_check": "n/a",
        "voice": voice.model_dump(),
    }


@app.get("/api/audio/{filename}")
def audio(filename: str) -> FileResponse:
    path = config.TTS_DIR / filename
    if not path.exists() or path.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav")


app.mount("/", StaticFiles(directory=str(config.ROOT_DIR / "web"), html=True), name="web")
