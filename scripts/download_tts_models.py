from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "runtime" / "models"


PIPER_VOICES = {
    "zh_CN-huayan-medium": "zh/zh_CN/huayan/medium",
    "en_US-lessac-medium": "en/en_US/lessac/medium",
}

HEAVY_MODELS = {
    "vibevoice_realtime_0_5b": "microsoft/VibeVoice-Realtime-0.5B",
    "chatterbox_turbo": "ResembleAI/Chatterbox-Turbo",
    "voxcpm2": "openbmb/VoxCPM2",
    "cosyvoice3_0_5b": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
}


def download_piper() -> None:
    target_root = MODEL_DIR / "piper"
    target_root.mkdir(parents=True, exist_ok=True)
    for name, remote_dir in PIPER_VOICES.items():
        target = target_root / name
        target.mkdir(parents=True, exist_ok=True)
        for suffix in [".onnx", ".onnx.json"]:
            filename = f"{name}{suffix}"
            source_path = f"{remote_dir}/{filename}"
            downloaded = hf_hub_download(
                repo_id="rhasspy/piper-voices",
                filename=source_path,
                local_dir=target,
                local_dir_use_symlinks=False,
            )
            destination = target / filename
            downloaded_path = Path(downloaded)
            if downloaded_path.resolve() != destination.resolve():
                destination.write_bytes(downloaded_path.read_bytes())
            print(f"piper: {destination}")


def download_heavy(model_id: str) -> None:
    repo_id = HEAVY_MODELS[model_id]
    target = MODEL_DIR / model_id
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=target,
        local_dir_use_symlinks=False,
    )
    print(f"{model_id}: {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model",
        choices=["piper", *HEAVY_MODELS.keys(), "all-heavy"],
        help="Model family to download.",
    )
    args = parser.parse_args()
    if args.model == "piper":
        download_piper()
    elif args.model == "all-heavy":
        for model_id in HEAVY_MODELS:
            download_heavy(model_id)
    else:
        download_heavy(args.model)


if __name__ == "__main__":
    main()
