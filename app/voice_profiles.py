from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


VoiceMode = Literal["preset", "design", "clone"]


class VoiceProfile(BaseModel):
    id: str
    label: str
    mode: VoiceMode = "preset"
    speaker: str
    native_language: str
    description: str
    engines: list[str]


PRESET_VOICES: list[VoiceProfile] = [
    VoiceProfile(
        id="vits_melo_zh_en",
        label="vits-melo-tts-zh_en",
        speaker="0",
        native_language="Chinese + English",
        engines=["sherpa_vits_melo"],
        description="Low-latency local sherpa-onnx MeloTTS voice.",
    ),
    VoiceProfile(
        id="kokoro_zf_001",
        label="Kokoro zf_001",
        speaker="3",
        native_language="Chinese female",
        engines=["sherpa_kokoro_v1_1"],
        description="Kokoro multi-lang v1.1 Chinese female voice.",
    ),
    VoiceProfile(
        id="kokoro_zm_001",
        label="Kokoro zm_001",
        speaker="58",
        native_language="Chinese male",
        engines=["sherpa_kokoro_v1_1"],
        description="Kokoro multi-lang v1.1 Chinese male voice.",
    ),
    VoiceProfile(
        id="cosyvoice2_default",
        label="CosyVoice2 zero-shot default",
        speaker="0",
        native_language="Chinese + English",
        engines=["cosyvoice2_0_5b"],
        description="CosyVoice2 zero-shot voice using the configured prompt audio.",
    ),
    VoiceProfile(
        id="piper_zh_huayan_medium",
        label="Piper zh_CN huayan medium",
        speaker="zh_CN-huayan-medium",
        native_language="Chinese",
        engines=["piper_tts"],
        description="Piper fixed Chinese voice. Stable VITS/ONNX baseline.",
    ),
    VoiceProfile(
        id="piper_en_lessac_medium",
        label="Piper en_US lessac medium",
        speaker="en_US-lessac-medium",
        native_language="English",
        engines=["piper_tts"],
        description="Piper fixed US English voice. Stable VITS/ONNX baseline.",
    ),
    VoiceProfile(
        id="vibevoice_default",
        label="VibeVoice default",
        speaker="default",
        native_language="English",
        engines=["vibevoice_realtime_0_5b"],
        description="Placeholder voice for VibeVoice-Realtime worker.",
    ),
    VoiceProfile(
        id="chatterbox_default",
        label="Chatterbox default clone",
        speaker="default",
        native_language="Multilingual",
        engines=["chatterbox_turbo"],
        description="Placeholder voice for Chatterbox-Turbo worker.",
    ),
    VoiceProfile(
        id="voxcpm2_default",
        label="VoxCPM2 default",
        speaker="default",
        native_language="Multilingual",
        engines=["voxcpm2"],
        description="Placeholder voice for VoxCPM2 worker.",
    ),
    VoiceProfile(
        id="cosyvoice3_default",
        label="CosyVoice3 default",
        speaker="default",
        native_language="Multilingual",
        engines=["cosyvoice3_0_5b"],
        description="Placeholder voice for CosyVoice3 worker.",
    ),
    VoiceProfile(
        id="Vivian",
        label="Vivian",
        speaker="Vivian",
        native_language="Chinese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Bright, slightly edgy young female voice.",
    ),
    VoiceProfile(
        id="Serena",
        label="Serena",
        speaker="Serena",
        native_language="Chinese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Warm, gentle young female voice.",
    ),
    VoiceProfile(
        id="Uncle_Fu",
        label="Uncle Fu",
        speaker="Uncle_Fu",
        native_language="Chinese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Seasoned male voice with a low, mellow timbre.",
    ),
    VoiceProfile(
        id="Dylan",
        label="Dylan",
        speaker="Dylan",
        native_language="Chinese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Youthful Beijing male voice with a clear, natural timbre.",
    ),
    VoiceProfile(
        id="Eric",
        label="Eric",
        speaker="Eric",
        native_language="Chinese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Lively Chengdu male voice with a slightly husky brightness.",
    ),
    VoiceProfile(
        id="Ryan",
        label="Ryan",
        speaker="Ryan",
        native_language="English",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Dynamic male voice with strong rhythmic drive.",
    ),
    VoiceProfile(
        id="Aiden",
        label="Aiden",
        speaker="Aiden",
        native_language="English",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Sunny American male voice with a clear midrange.",
    ),
    VoiceProfile(
        id="Ono_Anna",
        label="Ono Anna",
        speaker="Ono_Anna",
        native_language="Japanese",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Playful Japanese female voice with a light, nimble timbre.",
    ),
    VoiceProfile(
        id="Sohee",
        label="Sohee",
        speaker="Sohee",
        native_language="Korean",
        engines=["qwen3_tts", "faster_qwen3_tts"],
        description="Warm Korean female voice with rich emotion.",
    ),
]


def get_voice_profile(voice_id: str) -> VoiceProfile:
    for voice in PRESET_VOICES:
        if voice.id == voice_id:
            return voice
    raise KeyError(voice_id)
