# Changelog

## [v0.1.1] - 2027-01-01

### 🚀 预上传接口、长音频锚点精度与速度跃升

- **新增预上传接口 `POST /v1/upload` 与 `task_id` 原地复用 (`src/subtitle_aligner/api/routes_tasks.py`, `schemas.py`)**:
  - 支持零排队、零显存预上传 `audio` / `script` / `script_text` / `srt`（支持携带同一 `task_id` 分步补传），原子落盘至 `tasks/<task_id>/` 并写 `upload_meta.json`；
  - `POST /v1/align` 支持传 `task_id` 原地复用预上传目录，所有输入、参数快照（`request.json`）、报错堆栈（`error.json`）与输出产物统一收口在同一目录。
- **修复长音频分块接缝漂移并提速 3.2× (`core/script_matcher.py`, `core/long_audio_aligner.py`, `config.yaml`)**:
  - 将长音频锚点扫描改为仅识别每个分块首个有效人声（按 VAD 跳过块首长静音/纯音乐）后的 20 秒片段，彻底规避长切片尾部截断造成的切点左偏；
  - `overlap_pad_sec` 默认置为 `0.0`，消除重叠语音重复识别干扰；
  - 28.95 分钟实测耗时由 `175.9 s` 降至 `54.6 s`（CLI）/ `63.8 s`（HTTP），全片 633 条 0 异常告警。
- **增强无稿模式与异常巡检 (`models/asr_engine.py`, `core/long_audio_aligner.py`, `core/pipeline.py`)**:
  - `Qwen3ASRModel` 显式放宽 `max_new_tokens=2048`，并将 `transcribe` 模式单块时长控制在 `<= 95s`，双重防止尾部截断；
  - 新增 `ABNORMAL_LOCAL_ALIGNMENT` 全片语速异常自动巡检；
  - 修复 `POST /cancel/{task_id}` → `POST /free` 显存释放竞态（支持最多等待 10s 等取消任务退出后再卸载模型）。

## [v0.1.0] - 2027-01-01

- 初始版本：独立字幕生成与强制对齐引擎（`Qwen3-ForcedAligner-0.6B` + `Qwen3-ASR-0.6B` + `Silero VAD`），支持 `align` / `realign_srt` / `transcribe` 三模式、中文 TN 双向映射、`jieba` 词边界断句、空闲区间无碰撞缓冲、首尾顶边、去标点渲染、CLI 与 FastAPI 服务（`config.yaml` + Bearer Token 鉴权）。
