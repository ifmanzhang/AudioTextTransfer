**中文** | [English](README.en.md)

# AudioTextTransfer · 本地语音合成评测台

在同一个网页里试听和比较 **9 个开源语音合成（TTS）模型**，找出适合实时对话的方案。也支持本地语音转文字。

作者：张一蕃 · [作品集](https://yifanzhang.dev)

## 结论

**中英文实时对话优先试 Kokoro，只用英文可选 Piper。** 逐句独立合成时，生成式模型容易出现音色和语气漂移，这两个模型的一致性够用。

| 用途 | 选择 | 依据 |
|---|---|---|
| 中英文实时对话 | Kokoro v1.1 | 速度达标，一致性够用；中文听感 6/10，英文可用 |
| 英文稳定基线 | Piper | 速度达标，一致性好，但声音偏机械 |
| 中文音质优先 | faster-qwen3-tts（Vivian 音色） | 中文听感 7/10，在 3 个有评分的模型中最高；句间仍有漂移，英文未评分 |

<details>
<summary>其余 6 个模型的结果</summary>

| 模型 | 结果 |
|---|---|
| VITS / MeloTTS | 速度达标，但中文听感仅 4/10，英文准确度不足 |
| Qwen3-TTS 0.6B | 太慢，未完成评分 |
| VoxCPM2 | 太慢，句间一致性很差 |
| Chatterbox-Turbo | 短句流式合成时失败或卡住 |
| CosyVoice2 0.5B | 太慢，中英文输出都有错误 |
| CosyVoice3 0.5B | 偏慢，英文输出未通过内容校验 |

</details>

> 听感分数为单人主观评分。测试于 2026 年 5 月在一台 Windows 电脑上完成，只代表该环境。

## 评测方法

用中英文短句逐句流式合成，比较速度、音色一致性、听感和内容准确度。部分合成语音再用 SenseVoice 转回文字，与原句对照，找出“有声音但内容错误”的情况。部分模型未完成全部评分。

完整记录见[评测笔记](docs/tts_model_evaluation.md)。

## 运行

需要 Conda 和 Python 3.12，建议使用 NVIDIA 显卡。

```powershell
conda create -n audiotexttransfer python=3.12 -y
conda activate audiotexttransfer
pip install -r requirements.txt
pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
conda install -c conda-forge sox -y
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

打开 <http://127.0.0.1:7860>。各模型的准备方式不同：

- **Kokoro（默认）和 VITS / MeloTTS**：手动下载，分别放到 `runtime/models/kokoro-multi-lang-v1_1` 和 `runtime/models/vits-melo-tts-zh_en`。
- **Piper**：运行 `python scripts/download_tts_models.py piper`。
- **Qwen3-TTS、faster-qwen3-tts 和 SenseVoice**：首次使用时自动下载。
- **CosyVoice、VoxCPM2 和 Chatterbox**：需要额外配置；CosyVoice3 的运行脚本未包含在仓库中。

<details>
<summary>接口与目录</summary>

| 接口 | 作用 |
|---|---|
| `POST /api/tts` | 文字转语音 |
| `POST /api/stt` | 语音转文字，表单字段为 `audio` |
| `GET /api/tts-engines` | 列出模型 |
| `GET /api/voices` | 列出音色 |
| `POST /api/release` | 释放模型和显存 |
| `GET /api/health` | 检查服务状态 |

`POST /api/tts` 的请求示例：

```json
{
  "text": "This is a short English test.",
  "engine": "sherpa_kokoro_v1_1",
  "voice_id": "kokoro_zf_001",
  "language": "en"
}
```

| 路径 | 内容 |
|---|---|
| `app/` | FastAPI 后端、模型接入、音色配置 |
| `web/` | 测试网页 |
| `scripts/` | 下载模型的脚本、在独立环境中运行模型的脚本 |
| `docs/` | 评测笔记 |
| `runtime/` | 模型、生成的音频和缓存，不进入 Git |

</details>

## 许可

代码采用 [MIT 许可证](LICENSE)。各模型按各自的许可证使用。
