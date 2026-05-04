# TTS Model Evaluation Notes

Date: 2026-05-03

## Current English Short-Sentence Streaming Test

Current UI order after removing the uninstalled VibeVoice entry.

| # | Model | Custom voice support in current app | English speed | English consistency | English quality / issue | User verdict |
|---|---|---|---|---|---|---|
| 1 | sherpa-onnx Kokoro multi-lang v1.1 | Preset speaker only | Fast enough technically | Usable | English generation is usable | Usable |
| 2 | sherpa-onnx VITS/MeloTTS zh_en | Preset speaker only | Fast enough technically | Not enough | Speech generation accuracy is not enough | Accuracy insufficient |
| 3 | Piper VITS/ONNX local voices | Preset speaker only | Meets speed requirement | Good consistency | A bit mechanical | Usable baseline, but mechanical |
| 4 | Chatterbox-Turbo | Reference-audio clone supported | Fails in UI / unstable cold start | Not scored | Fails or stalls in short streaming use | Failed |
| 5 | VoxCPM2 | Reference-audio clone and text voice design supported | Too slow | Very poor consistency | Tone/style consistency is far below requirement | Too slow, consistency extremely poor |
| 6 | Fun-CosyVoice3-0.5B-2512 | Reference-audio zero-shot / instruct control supported | Slow | Failed content consistency check | SenseVoice transcribed the generated English test audio as `I down Ill.` instead of the target sentence | Generation error persists |
| 7 | Qwen3-TTS-12Hz-0.6B-CustomVoice | Current UI uses preset voices only | Not scored | Not scored | Not explicitly re-scored in this English pass | Pending / not recorded |
| 8 | faster-qwen3-tts 0.6B CustomVoice | Current UI uses preset voices only | Not scored | Not scored | Not explicitly re-scored in this English pass | Pending / not recorded |
| 9 | CosyVoice2-0.5B | Default reference-audio zero-shot in current app | Slow | Failed content consistency check | SenseVoice transcribed the generated English test audio as empty / punctuation only instead of the target sentence | Generation error persists |

## Earlier Chinese Test Record

This table preserves the user scoring from the earlier 10-model UI order before VibeVoice was removed.

| Earlier # | Model in earlier UI order | Custom voice status | Chinese speed | Chinese voice/prosody score | Chinese notes |
|---|---|---|---|---|---|
| 1 | sherpa-onnx Kokoro multi-lang v1.1 | Asked whether customizable; effectively preset speaker in app | Meets requirement | 6/10 | Speed acceptable, tone/prosody acceptable but not ideal |
| 2 | sherpa-onnx VITS/MeloTTS zh_en | Preset speaker only | Fast enough | 4/10 | Stable but lower quality |
| 3 | Piper | Preset speaker only | Not usable in that pass | Not scored | Could not run then |
| 4 | VibeVoice-Realtime-0.5B | Not installed; later removed from test set | Missing | Not scored | Missing |
| 5 | Chatterbox-Turbo | Reference-audio clone supported | Missing at that time | Not scored | Missing |
| 6 | VoxCPM2 | Reference-audio clone / voice design supported | Missing at that time | Not scored | Missing |
| 7 | Fun-CosyVoice3-0.5B-2512 | Reference-audio zero-shot / instruct supported | Missing at that time | Not scored | Missing |
| 8 | Qwen3-TTS-12Hz-0.6B-CustomVoice | Preset voices in current UI | Too slow | Not scored | Overly slow |
| 9 | faster-qwen3-tts 0.6B CustomVoice | Preset voices in current UI | Slower but meets requirement | 7/10 | Vivian consistency acceptable; other voices not acceptable |
| 10 | CosyVoice2-0.5B | Reference-audio zero-shot | Too slow | Not scored | Too slow and generated garbled output |

## Working Interpretation

| Category | Models | Current conclusion |
|---|---|---|
| Best fixed-speaker stability baseline | Piper | Fast and consistent for English, but mechanical and not custom voice |
| Best Chinese preset-voice candidate so far | faster-qwen3-tts with Vivian | Best perceived Chinese quality, but style consistency remains a problem across short independent chunks |
| Custom-voice candidates with major issues | Chatterbox-Turbo, VoxCPM2, CosyVoice3, CosyVoice2 | All support some form of custom voice, but current Windows/local short-streaming behavior is not yet acceptable |
| Not worth keeping in first-line UI | VibeVoice-Realtime | Removed because it was missing and did not satisfy the custom-voice requirement |

## Current Failure Diagnosis

| Area | Symptom | Located cause | Fix attempted | Current status |
|---|---|---|---|---|
| GPU release after Stop | UI Stop did not free VRAM | Frontend Stop only cleared browser state; backend worker processes kept running | Added `/api/release`; Stop/Clear call it; backend kills worker process trees and scans orphan worker scripts | Fixed in code and verified with clean service start |
| GPU release after `/api/release` | Main Web service appeared in `nvidia-smi` after release | Release endpoint imported `torch` even when only external worker models were used, creating a CUDA context in the Web process | Release now imports/touches torch only if an in-process model was actually loaded | Fixed; clean service start no longer shows AudioTextTransfer in GPU process list |
| Worker release | Some worker child Python processes survived | `.cmd` wrapper was killed but child `python.exe` could survive | Release now uses `taskkill /T /F` for process tree and scans orphan worker scripts | Fixed in code |
| CosyVoice2 garbled output | English output completely garbled | `COSYVOICE_PROMPT_TEXT` in `app/config.py` was mojibake, causing prompt text/reference audio mismatch; English zero-shot with Chinese prompt can also drift | Rewrote config with Unicode-escaped correct prompt text; English now uses `inference_cross_lingual` | Backend returns audio; needs listening retest |
| CosyVoice3 garbled/failed output | English output garbled; short text sometimes produced no chunks | Worker prompt text was mojibake; cross-lingual path produced suspiciously long short-English output | Rewrote worker with Unicode-escaped prompt; English now uses official zero-shot prompt path with `text_frontend=False` | Backend returns audio at more plausible duration; needs listening retest |
| CosyVoice3 STT loop check | Generated audio does not match requested English text | Not caused by the temporary English reference audio; SenseVoice transcribed the reference audio correctly | Tested after cleaning old worker and using the new English reference; also tried enabling text frontend, which did not improve output | Still failed: generated audio transcribed as `I down Ill.` |
| CosyVoice2 STT loop check | Generated audio is silence/garble for the requested English text | Not fixed by mojibake prompt repair or English reference zero-shot path | Tested with the original SenseVoiceSmall STT loop; enabling text frontend made direct diagnosis hang, so it was reverted | Still failed: generated audio transcribed as empty / punctuation only |
| Kokoro/VITS failed after Stop/release changes | Models 1 and 2 returned `'NoneType' object has no attribute generate'` | `release()` methods were inserted inside `_load()` and cut off lazy loading | Moved release methods outside `_load()` for Qwen, faster-Qwen, Kokoro, and VITS | Fixed; model 1 is now user-rated usable; model 2 accuracy remains insufficient |
| Chatterbox-Turbo failed/slow | UI failed or appeared stuck | Cold start is very slow; English/Chinese short chunks can generate abnormal long audio | Kept worker persistent and releaseable | Still not acceptable for short streaming |
| VoxCPM2 slow/inconsistent | Too slow and poor tone consistency | Large model and each independent short chunk re-estimates prompt/prosody; no shared conversational state | Worker persistence only reduces cold start, not prosody drift | Not acceptable for current realtime target |
