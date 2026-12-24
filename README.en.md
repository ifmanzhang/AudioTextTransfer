[中文](README.md) | **English**

# AudioTextTransfer · Local Text-to-Speech Test Bench

Listen to and compare **nine open-source text-to-speech (TTS) models** on one web page, to find those suited to real-time conversation. Local speech-to-text is also supported.

By Yifan Zhang · [Portfolio](https://yifanzhang.dev/en/)

## Findings

**For real-time Chinese and English, try Kokoro first; for English only, Piper also works.** When each sentence is synthesised separately, generative models tend to drift in voice and tone. Kokoro and Piper are consistent enough to use.

| Use | Choice | Reason |
|---|---|---|
| Real-time Chinese and English | Kokoro v1.1 | Fast enough, usable consistency; 6/10 for Chinese listening quality, usable in English |
| Stable English baseline | Piper | Fast enough and consistent, but sounds mechanical |
| Best Chinese sound quality | faster-qwen3-tts (Vivian voice) | 7/10 for Chinese listening quality, the highest of the three models scored; still drifts between sentences; not scored in English |

<details>
<summary>Results for the other six models</summary>

| Model | Result |
|---|---|
| VITS / MeloTTS | Fast enough, but only 4/10 for Chinese listening quality; English accuracy is insufficient |
| Qwen3-TTS 0.6B | Too slow; scoring was not completed |
| VoxCPM2 | Too slow, with very poor consistency between sentences |
| Chatterbox-Turbo | Failed or stalled when streaming short sentences |
| CosyVoice2 0.5B | Too slow; output was wrong in both Chinese and English |
| CosyVoice3 0.5B | Rather slow; English output failed the content check |

</details>

> Listening scores are one person's subjective ratings. The tests were run on one Windows PC in May 2026 and represent only that setup.

## Method

Short Chinese and English sentences were synthesised one at a time in streaming mode, then compared on speed, voice consistency, listening quality and content accuracy. Some of the speech was transcribed back to text with SenseVoice and checked against the original, to catch audio that plays but says the wrong thing. Some models were not scored on every measure.

See the [evaluation notes](docs/tts_model_evaluation.md) for the full record.

## Getting started

You need Conda and Python 3.12. An NVIDIA GPU is recommended.

```powershell
conda create -n audiotexttransfer python=3.12 -y
conda activate audiotexttransfer
pip install -r requirements.txt
pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -c conda-forge sox -y
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860>. Model setup varies:

- **Kokoro (default) and VITS / MeloTTS.** Download them manually into `runtime/models/kokoro-multi-lang-v1_1` and `runtime/models/vits-melo-tts-zh_en`.
- **Piper.** Run `python scripts/download_tts_models.py piper`.
- **Qwen3-TTS, faster-qwen3-tts and SenseVoice.** They download on first use.
- **CosyVoice, VoxCPM2 and Chatterbox.** They need extra setup; the CosyVoice3 worker script is not included.

<details>
<summary>API and folders</summary>

| Endpoint | Purpose |
|---|---|
| `POST /api/tts` | Text to speech |
| `POST /api/stt` | Speech to text; the form field is `audio` |
| `GET /api/tts-engines` | List models |
| `GET /api/voices` | List voices |
| `POST /api/release` | Release models and GPU memory |
| `GET /api/health` | Check service status |

Example request for `POST /api/tts`:

```json
{
  "text": "This is a short English test.",
  "engine": "sherpa_kokoro_v1_1",
  "voice_id": "kokoro_zf_001",
  "language": "en"
}
```

| Path | Contents |
|---|---|
| `app/` | FastAPI backend, model integration and voice settings |
| `web/` | Test page |
| `scripts/` | Scripts that download models or run them in separate environments |
| `docs/` | Evaluation notes |
| `runtime/` | Models, generated audio and cache; not tracked by Git |

</details>

## Licence

The code is released under the [MIT License](LICENSE). Each model is used under its own licence.
