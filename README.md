# AudioTextTransfer · 本地语音合成评测台

在同一个网页里试听和比较 **9 个开源语音合成模型**，找出适合实时对话的方案。也支持本地语音转文字。

*A local test bench comparing nine open-source TTS models for low-latency, short-sentence streaming in Chinese and English, with SenseVoice speech-to-text.*

作者：张一蕃（ZHANG Yifan） · [作品集](https://yifanzhang.dev)

## 结论

**实时对话优先选固定音色模型。** 逐句独立合成时，生成式模型容易出现音色和语气漂移，固定音色模型更稳定。

| 用途 | 选择 | 依据 |
|---|---|---|
| 中英文实时对话 | Kokoro v1.1 | 速度达标，音色稳定，中文听感 6/10 |
| 英文稳定基线 | Piper | 速度达标，一致性好，但声音偏机械 |
| 中文音质优先 | faster-qwen3-tts（Vivian） | 中文听感 7/10，为本次最高，但句间仍有漂移 |

<details>
<summary>其余 6 个模型的结果</summary>

| 模型 | 结果 |
|---|---|
| VITS / MeloTTS | 速度很快，但中文听感仅 4/10，英文准确度不足 |
| Qwen3-TTS 0.6B | 偏慢，英文未完成评分 |
| VoxCPM2 | 太慢，句间一致性很差 |
| Chatterbox-Turbo | 短句流式合成时失败或卡住 |
| CosyVoice2 0.5B | 偏慢，英文输出未通过内容校验 |
| CosyVoice3 0.5B | 偏慢，英文输出未通过内容校验 |

</details>

听感分数为单人主观评分。测试于 2026 年 5 月在一台 Windows 电脑上完成，结果只代表该环境。完整记录见 [评测笔记](docs/tts_model_evaluation.md)。

## 评测方法

- **场景**：中英文短句，逐句流式合成。
- **指标**：速度、音色一致性、听感、内容准确度。
- **内容校验**：用 SenseVoice 把部分合成语音转回文字，与原句对照，找出“有声音但内容错误”的情况。

## 运行

需要 Python 3.12，建议使用 NVIDIA 显卡。

```powershell
conda create -n audiotexttransfer python=3.12 -y
conda activate audiotexttransfer
pip install -r requirements.txt
pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -c conda-forge sox -y
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

打开 <http://127.0.0.1:7860>。首次使用会下载模型。CosyVoice、VoxCPM2 和 Chatterbox 需要单独配置环境。

## 接口

| 接口 | 作用 |
|---|---|
| `POST /api/tts` | 文字转语音 |
| `POST /api/stt` | 语音转文字，表单字段为 `audio` |
| `GET /api/tts-engines` | 列出模型 |
| `GET /api/voices` | 列出音色 |
| `POST /api/release` | 释放模型和显存 |
| `GET /api/health` | 检查服务状态 |

```json
{
  "text": "This is a short English test.",
  "engine": "sherpa_kokoro_v1_1",
  "voice_id": "kokoro_zf_001",
  "language": "en"
}
```

## 目录

| 路径 | 内容 |
|---|---|
| `app/` | FastAPI 后端、模型接入、音色配置 |
| `web/` | 测试网页 |
| `scripts/` | 模型下载、独立环境的模型进程 |
| `docs/` | 评测笔记 |

模型、生成的音频和缓存都放在 `runtime/`，不进入 Git。
