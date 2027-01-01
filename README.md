# Subtitle Aligner

- **代码仓库**：[https://github.com/touge/subtitle-aligner](https://github.com/touge/subtitle-aligner)
- **统一模型仓库（ModelScope）**：[https://www.modelscope.cn/models/NickYuan/subtitle-aligner](https://www.modelscope.cn/models/NickYuan/subtitle-aligner)

独立音频字幕生成与强制对齐引擎（CLI + HTTP 服务），基于：

- **`Qwen/Qwen3-ForcedAligner-0.6B`**：非自回归字/词级时间戳强制对齐（80 ms 时间栅格，单段上限 5 分钟）
- **`Qwen/Qwen3-ASR-0.6B`**：长音频锚点粗扫 & 无稿识别（默认 `transformers` 路径，Windows/Linux 通用）
- **`Silero VAD v5`**：纯 CPU 静音缝检测与无漂移切片

---

## 环境安装（实测基线：Python 3.11 + `torch 2.11.0+cu128`）

推荐使用 **`uv pip`**（并发解压安装比 `pip` 快 5~10 倍）：

> **系统前提**：需安装 `ffmpeg`（已加入 `PATH`）与 NVIDIA CUDA 驱动（本机 RTX 4090 / 驱动 `610.88` 实测通过）。

### 1. 创建本地环境

```powershell
# Windows（推荐 conda 本地目录，launcher.bat / launcher.sh 均优先探测 ./python3.11）
conda create -p .\python3.11 python=3.11 -y
conda activate .\python3.11
```

### 2. 安装核心与工具依赖（阿里云国内镜像）

```powershell
uv pip install --python .\python3.11\python.exe -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/
```

### 3. 安装 PyTorch CUDA（`cu128`）

国内环境推荐走**上海交大镜像**（实测约 2~3 分钟；海外官方源易因小包超时）：

```powershell
# 国内镜像（推荐，加 --no-deps 避免覆盖已装好的小包）
uv pip install --python .\python3.11\python.exe --no-deps torch==2.11.0+cu128 torchaudio==2.11.0+cu128 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/

# 或 PyTorch 官方源（海外/代理网络）
uv pip install --python .\python3.11\python.exe torch==2.11.0+cu128 torchaudio==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

### 4. 以 editable 模式安装本项目

```powershell
uv pip install --python .\python3.11\python.exe -e . --no-deps --no-build-isolation
```

### 5. 下载本地模型权重

- **统一模型仓库（ModelScope，国内推荐，已同时包含两个模型）**：[https://www.modelscope.cn/models/NickYuan/subtitle-aligner](https://www.modelscope.cn/models/NickYuan/subtitle-aligner)
  ```bash
  modelscope download --model NickYuan/subtitle-aligner --local_dir models
  ```
- **或分别从上游仓库下载（备用）**：
  ```powershell
  # ModelScope 上游
  .\python3.11\python.exe scripts/download_models.py --source modelscope --targets aligner asr --models-dir ./models

  # 或 Hugging Face 上游
  .\python3.11\python.exe scripts/download_models.py --source huggingface --targets aligner asr --models-dir ./models
  ```
- *注：`models/` 整个目录已被 `.gitignore` 忽略（服务器部署时通常为软链接），仓库不再追踪其中任何文件。*

### 6. 安装自检与单元测试

```powershell
.\python3.11\Scripts\subtitle-aligner.exe doctor
.\python3.11\python.exe -m pytest -v
```

### 安装踩坑记录
- **`transformers` 版本锁定**：直接保留 `qwen-asr==0.0.6` 官方锁定的 `transformers==4.57.6` + `huggingface-hub==0.36.2`，避免高版本接口变动导致加载失败。
- **`setuptools<82`**：`jieba==0.42.1` 依赖 `pkg_resources`，`requirements.txt` 已锁定 `setuptools<82`（实测 `81.0.0`）。
- **海外 PyTorch 源超时**：`uv pip` 拉 `download.pytorch.org` 时偶发 `networkx` 等小依赖 30s 超时，先走阿里云装 `requirements.txt` 再走交大镜像 `--no-deps` 装 `torch`/`torchaudio` 可彻底规避。

---

## 配置（统一使用根目录 `config.yaml`）

全部服务、鉴权、模型、切块、断句与缓冲参数均在项目根目录 [config.yaml](config.yaml) 中管理（不使用 `.env`）：

- `api.token`：Bearer Token 鉴权（环境变量 `SUBTITLE_API_TOKEN` 优先级更高；留空 `""` 可关闭鉴权）
- `server.host / server.port / server.tasks_dir`：HTTP 服务监听与任务目录（默认 `0.0.0.0:7014`）
- `cleanup.*`：启动及周期性过期产物清理（默认 24 小时）
- `subtitle.strip_all_punct`：默认 `true`（最终字幕去除全部标点，句中停顿标点转空格，保留 `Orch-OR` / `3.14` 等）
- `subtitle.pad_start_ms / pad_end_ms / min_gap_ms`：空闲区间无碰撞缓冲（默认 `80 / 120 / 40`，仅作用于 SRT，`words.json` 保持纯物理时间戳）
- `subtitle.snap_edges`：默认 `true`（字幕驱动视频时间轴：首条顶 `00:00:00,000`，末条顶音频总时长）

---

## 目录结构

```text
subtitle-aligner/
├── config.yaml                 # 统一项目配置（含 api.token 鉴权）
├── requirements.txt            # 实测锁定依赖清单
├── launcher.bat                # Windows 一键启动脚本
├── launcher.sh                 # Linux/macOS 启动脚本
├── models/                     # 本地模型权重目录（不入 git）
│   ├── qwen3-forced-aligner-0.6b/
│   └── qwen3-asr-0.6b/
├── scripts/                    # 模型下载与长音频压测脚本
├── src/subtitle_aligner/
│   ├── settings.py             # config.yaml 加载器
│   ├── schemas.py              # 核心数据契约
│   ├── exceptions.py           # 领域异常
│   ├── models/                 # ModelRegistry 与 VAD/ASR/Aligner 推理封装
│   ├── core/                   # 纯算法流水线（零 Web 依赖）
│   ├── runtime/                # 单卡 FIFO 队列 Worker 与清理逻辑
│   ├── api/                    # FastAPI 路由、Bearer 鉴权与 OpenAPI 模型
│   └── cli.py                  # CLI 入口（doctor / run / serve）
└── tests/unit/                 # 核心与 API 单元测试（无需 GPU）
```

---

## 启动 HTTP 服务

```powershell
# Windows 启动脚本（默认读取 config.yaml 端口 7014）
.\launcher.bat

# Linux / macOS
chmod +x launcher.sh && ./launcher.sh

# CLI 启动
.\python3.11\Scripts\subtitle-aligner.exe serve
```

Swagger 文档：`http://127.0.0.1:7014/docs`

### 主要 HTTP 接口

| 方法与路径 | 鉴权 | 说明 |
| :--- | :---: | :--- |
| `GET /health` | 免鉴权 | 健康检查、队列水位与显存状态 |
| `POST /free` | Bearer | 卸载全部模型释放显存（若活跃任务正在取消中，最多等待 10s 等其退出后再卸载） |
| `POST /v1/upload` | Bearer | 预上传 `audio` / `script` / `srt`（返回 `task_id`，直接落盘 `tasks/<task_id>/`，零排队、零显存） |
| `POST /v1/align` | Bearer | 提交 `align` / `realign_srt` / `transcribe` 任务（推荐传 `task_id` 原地复用预上传文件，也兼容直传） |
| `GET /v1/align/{task_id}` | Bearer | 查询简洁状态 |
| `GET /v1/align/{task_id}/result` | Bearer | 获取完整 `srt_content`、`summary` 与相对下载链接 |
| `GET /status/{task_id}` | Bearer | 轮询任务进度（`pending`/`processing`/`completed`/`failed` + `0~100` 进度） |
| `POST /cancel/{task_id}` | Bearer | 取消排队中或执行中的任务 |
| `GET /files/{task_id}/{filename}` | Bearer 或 `?token=` | 下载 `output.srt` / `words.json` / `summary.json` |

---

## CLI 使用

```powershell
# 自检
.\python3.11\Scripts\subtitle-aligner.exe doctor

# 原稿强制对齐（默认输出到输入音频同级目录）
.\python3.11\Scripts\subtitle-aligner.exe run --mode align --audio demo.wav --script article.md

# 旧 SRT 重对齐
.\python3.11\Scripts\subtitle-aligner.exe run --mode realign_srt --audio demo.wav --srt old.srt

# 无稿识别 + 对齐
.\python3.11\Scripts\subtitle-aligner.exe run --mode transcribe --audio demo.wav
```

---

## 28.95 分钟真实长音频实测基线（RTX 4090）

- 文本字符保真：`7148 / 7148`（100% 零错字零漏字），直接对齐覆盖率 `100.0%`
- VAD 切块：`9` 块，`forced_cut_count = 0`，块首锚点平均相似度 `0.9285`，全片 `0` 条异常告警
- 耗时：`54.6 s`（CLI 实测）/ `63.8 s`（HTTP 实测，仅扫每块首个开口后 20 秒锚点，较全块粗扫提速 3.2×）
- 显存：双模型常驻稳态 `3.19 GB`，推理峰值 `max_allocated = 8.91 GB` / `reserved = 16.34 GB`（空闲 `POST /free` 或 300s TTL 后归零）
