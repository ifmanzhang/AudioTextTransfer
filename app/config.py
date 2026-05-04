from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT_DIR / "runtime"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
TTS_DIR = RUNTIME_DIR / "tts"
NUMBA_CACHE_DIR = RUNTIME_DIR / "numba_cache"
MODEL_DIR = RUNTIME_DIR / "models"

os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))

_CONDA_BIN_PATHS = [
    Path(sys.prefix),
    Path(sys.prefix) / "Library" / "bin",
    Path(sys.prefix) / "Scripts",
]
os.environ["PATH"] = os.pathsep.join(
    [str(path) for path in _CONDA_BIN_PATHS if path.exists()]
    + [os.environ.get("PATH", "")]
)


def _cached_hf_snapshot(repo_id: str) -> str:
    cache_name = "models--" + repo_id.replace("/", "--")
    snapshots_dir = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    if not snapshots_dir.exists():
        return repo_id
    snapshots = sorted(
        [path for path in snapshots_dir.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return str(snapshots[0]) if snapshots else repo_id


SENSEVOICE_MODEL = os.getenv("SENSEVOICE_MODEL", "iic/SenseVoiceSmall")
SENSEVOICE_DEVICE = os.getenv("SENSEVOICE_DEVICE", "cuda:0")

SHERPA_TTS_MODEL_DIR = Path(
    os.getenv("SHERPA_TTS_MODEL_DIR", str(MODEL_DIR / "vits-melo-tts-zh_en"))
)
KOKORO_TTS_MODEL_DIR = Path(
    os.getenv("KOKORO_TTS_MODEL_DIR", str(MODEL_DIR / "kokoro-multi-lang-v1_1"))
)
SHERPA_TTS_NUM_THREADS = int(os.getenv("SHERPA_TTS_NUM_THREADS", "4"))

_DEFAULT_QWEN_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
QWEN_TTS_MODEL = os.getenv(
    "QWEN_TTS_MODEL",
    _cached_hf_snapshot(_DEFAULT_QWEN_TTS_MODEL),
)
QWEN_TTS_DEVICE = os.getenv("QWEN_TTS_DEVICE", "cuda:0")
QWEN_TTS_DTYPE = os.getenv("QWEN_TTS_DTYPE", "bfloat16")
QWEN_TTS_ATTENTION = os.getenv("QWEN_TTS_ATTENTION", "sdpa")

COSYVOICE_REPO_DIR = Path(
    os.getenv("COSYVOICE_REPO_DIR", str(ROOT_DIR / "runtime" / "vendors" / "CosyVoice"))
)
COSYVOICE_MODEL_DIR = Path(
    os.getenv("COSYVOICE_MODEL_DIR", str(MODEL_DIR / "CosyVoice2-0.5B"))
)
COSYVOICE_PROMPT_WAV = Path(
    os.getenv("COSYVOICE_PROMPT_WAV", str(COSYVOICE_REPO_DIR / "asset" / "zero_shot_prompt.wav"))
)
COSYVOICE_PROMPT_TEXT = os.getenv(
    "COSYVOICE_PROMPT_TEXT",
    "\u5e0c\u671b\u4f60\u4ee5\u540e\u80fd\u591f\u505a\u7684\u6bd4\u6211\u8fd8\u597d\u5466\u3002",
)
COSYVOICE_ENGLISH_PROMPT_WAV = Path(
    os.getenv("COSYVOICE_ENGLISH_PROMPT_WAV", str(RUNTIME_DIR / "reference" / "english_prompt.wav"))
)
_ENGLISH_PROMPT_TEXT_FILE = RUNTIME_DIR / "reference" / "english_prompt.txt"
COSYVOICE_ENGLISH_PROMPT_TEXT = os.getenv(
    "COSYVOICE_ENGLISH_PROMPT_TEXT",
    _ENGLISH_PROMPT_TEXT_FILE.read_text(encoding="utf-8").strip()
    if _ENGLISH_PROMPT_TEXT_FILE.exists()
    else "This is a clear English reference voice for speech synthesis.",
)

PIPER_MODEL_DIR = Path(os.getenv("PIPER_MODEL_DIR", str(MODEL_DIR / "piper")))
PIPER_EXECUTABLE = os.getenv("PIPER_EXECUTABLE", "")
WORKER_DIR = RUNTIME_DIR / "workers"


def ensure_runtime_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    WORKER_DIR.mkdir(parents=True, exist_ok=True)
