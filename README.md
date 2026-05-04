# AudioTextTransfer

Local speech/text conversion and TTS model evaluation workspace.

This project started as a local low-latency speech-to-text and text-to-speech app. It now also includes a short-sentence streaming TTS test bench used to compare open-source models for realtime interaction, voice consistency, latency, truncation, silence, and English/Chinese accuracy.

## Current Scope

- STT: `SenseVoiceSmall` via FunASR
- TTS test UI: local FastAPI backend plus static browser frontend
- Main test target: low-latency short-sentence streaming TTS
- Languages tested: Chinese and English
- Runtime artifacts, downloaded models, generated audio, and local caches live under `runtime/` and are ignored by git.

## Quick Start

Use Python 3.12 for the main app environment.

```powershell
conda create -n audiotexttransfer python=3.12 -y
conda activate audiotexttransfer
pip install -r requirements.txt
pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -n audiotexttransfer -c conda-forge sox -y
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open:

```text
http://127.0.0.1:7860
```

The first request may download model weights. Keep the server running after warm-up when measuring latency.

## API

- `GET /api/health`
- `GET /api/voices`
- `GET /api/tts-engines`
- `POST /api/stt` with multipart field `audio`
- `POST /api/tts`
- `POST /api/release` to release loaded models/workers after testing

Example TTS payload:

```json
{
  "text": "This is a short English test.",
  "engine": "sherpa_kokoro_v1_1",
  "voice_id": "kokoro_zf_001",
  "language": "en"
}
```

Generated TTS files are written to `runtime/tts`.

## Tested Model Summary

The table below summarizes local testing focused on short-sentence streaming, realtime response, voice/prosody consistency, and English/Chinese content correctness.

| # | Model | Speed | Chinese result | English result | Voice consistency | Custom voice support | Current conclusion |
|---|---|---|---|---|---|---|---|
| 1 | `sherpa_kokoro_v1_1` | Fast enough for realtime | User score about 6/10 | Usable | Stable | Preset speakers in current app | Best lightweight fixed-speaker baseline |
| 2 | `sherpa_vits_melo` | Very fast | User score about 4/10 | Accuracy insufficient | Stable but mechanical | Preset speakers | Good speed floor, quality too low |
| 3 | `Piper` | Meets speed requirement | Earlier run had setup issues | Usable, but mechanical | Good | Voice files can be swapped, not flexible cloning | Stable baseline if mechanical speech is acceptable |
| 4 | `Chatterbox-Turbo` | Failed or unstable in current UI | Not reliably scored | Failed/stalled in short streaming | Not reliable | Reference-audio cloning supported | Not usable in current local setup |
| 5 | `VoxCPM2` | Too slow | Poor consistency | Too slow and inconsistent | Very poor for independent short chunks | Reference audio / voice design supported | Not suitable for realtime short streaming |
| 6 | `Fun-CosyVoice3-0.5B-2512` | Slow | Not reliably scored | Failed SenseVoice loop check; generated audio transcribed as `I down Ill.` | Not reliable | Zero-shot / instruct voice control supported | Current local English path is unusable |
| 7 | `Qwen3-TTS-12Hz-0.6B-CustomVoice` | Slow to moderate | Not fully rescored in final pass | Not fully rescored in final pass | Has short-chunk drift risk | Preset voices currently; custom voice theoretically possible | Candidate only if quality is prioritized over realtime stability |
| 8 | `faster-qwen3-tts` | Faster than Qwen3-TTS, slower than fixed-speaker ONNX models | Best perceived Chinese result so far; Vivian about 7/10 | Not selected as English baseline | Vivian is acceptable; other voices drift more | Preset voices currently; custom voice may be possible later | Best Chinese quality candidate, but short independent chunks still drift |
| 9 | `CosyVoice2-0.5B` | Slow | Too slow and garbled in earlier test | Failed SenseVoice loop check; generated audio transcribed as empty/punctuation only | Not reliable | Zero-shot reference audio supported | Current local English path is unusable |

## Practical Findings

- For realtime interaction, fixed-speaker models such as Kokoro or Piper are much more stable than generative zero-shot models when each short sentence is synthesized independently.
- `faster-qwen3-tts` produced the best perceived Chinese quality with the Vivian voice, but style consistency still drifts across short chunks.
- CosyVoice2 and CosyVoice3 both support custom voice workflows, but the current local Windows short-English path failed content checks even after prompt/reference fixes.
- VoxCPM2 and Chatterbox-Turbo are not currently acceptable for this realtime short-streaming target in this setup.
- If every punctuation mark is synthesized as a separate request, many generative TTS models lose style continuity. Semantic chunking is more realistic than punctuation-only splitting.

## Evaluation Notes

Detailed notes are kept in:

```text
docs/tts_model_evaluation.md
```

The most important closed-loop check used the original STT stack, `SenseVoiceSmall`, to transcribe generated TTS audio and verify whether the output matched the requested text.

## Voice Profiles

The app exposes voice profiles through a shared shape so preset, voice-design, and voice-clone workflows can coexist:

- `preset`: current fixed voices
- `design`: future natural-language voice design
- `clone`: future reference-audio voice clone

Qwen-family preset voices currently include:

- `Vivian`
- `Serena`
- `Uncle_Fu`
- `Dylan`
- `Eric`
- `Ryan`
- `Aiden`
- `Ono_Anna`
- `Sohee`

## Notes

When testing JSON APIs from PowerShell, prefer Python `requests` or browser requests for Chinese text. Some PowerShell body paths can send non-UTF-8 JSON and make TTS generate the wrong speech.

CosyVoice has a separate official dependency stack and often expects its own Python 3.10 environment. Avoid installing its pinned requirements into the main `audiotexttransfer` environment unless you are ready to retest the other backends.
