# 智能分镜关键帧提取工具

该工具可以将本地视频按照指定频率抽帧，然后调用 OpenAI 官方多模态模型（默认 `gpt-4o-mini`）自动筛选适合作为故事分镜的关键帧。入选的关键帧会输出为 JSON，同时也可以保存为图片文件。

## 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

工具默认会读取 `.env` 或环境变量中的 `OPENAI_API_KEY`。你可以创建 `.env` 文件：

```
OPENAI_API_KEY=sk-...
```

## 使用方法

```bash
python keyframe_extractor.py example.mp4 --fps 0.5 --batch-size 6 --output-dir output
```

参数说明：

- `video`：输入视频路径。
- `--fps`：从视频中抽取候选帧的频率，默认每秒 1 帧。
- `--batch-size`：每次发送给模型的帧数，默认 8。
- `--model`：要调用的 OpenAI 多模态模型，默认 `gpt-4o-mini`。
- `--max-frames`：抽帧的最大数量上限（可选）。
- `--output-dir`：若指定，则保存入选帧及 `manifest.json`。

程序执行后，会在控制台输出模型返回的帧选择结果 JSON，并提示入选帧数量。如果指定了 `--output-dir`，则会在该目录下生成入选帧图片和 `manifest.json`，其中包含帧索引、时间戳与模型给出的理由。
