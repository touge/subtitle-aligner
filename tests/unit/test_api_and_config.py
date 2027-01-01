from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from subtitle_aligner.api.app import create_app
from subtitle_aligner.schemas import AlignResult, AlignSummary, SubtitleCue, WordTimestamp
from subtitle_aligner.settings import load_settings


class _FakeRegistry:
    def status(self):
        return {"loaded_models": {}, "low_vram_mode": False, "vram": None}

    def unload_all_models(self):
        return None


class _FakePipeline:
    def __init__(self, settings):
        self.settings = settings
        self.registry = _FakeRegistry()

    def run(self, request, on_progress=None, cancel_event=None):
        if on_progress:
            on_progress(50.0, "fake running")
        cues = [SubtitleCue(index=1, start_ms=0, end_ms=2000, text="测试字幕")]
        words = [WordTimestamp(index=0, text="测试", spoken="测试", start_sec=0.1, end_sec=1.9)]
        summary = AlignSummary(
            mode=request.mode,
            language=request.language,
            audio_duration_sec=2.0,
            cue_count=1,
            char_count=4,
            normalized_char_count=4,
            chunk_count=1,
            first_cue_start_sec=0.0,
            last_cue_end_sec=2.0,
            avg_cps=2.0,
            max_line_chars=4,
            alignment_coverage=1.0,
            elapsed_sec=0.01,
        )
        return AlignResult(
            cues=cues,
            words=words,
            srt_content="1\n00:00:00,000 --> 00:00:02,000\n测试字幕\n",
            summary=summary,
        )


def test_load_settings_from_yaml(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
server:
  port: 7999
  tasks_dir: "my_tasks"
api:
  token: "secret-123"
subtitle:
  pad_start_ms: 80
  pad_end_ms: 120
  min_gap_ms: 40
  snap_edges: true
""",
        encoding="utf-8",
    )
    s = load_settings(cfg_file)
    assert s.subtitle_port == 7999
    assert s.subtitle_work_dir == (tmp_path / "my_tasks").resolve()
    assert s.api_token == "secret-123"
    assert s.pad_start_ms == 80
    assert s.pad_end_ms == 120
    assert s.min_gap_ms == 40
    assert s.snap_edges is True


def test_api_auth_submit_status_result_and_download(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
server:
  tasks_dir: "tasks"
api:
  token: "test-token-xyz"
cleanup:
  enabled: false
""",
        encoding="utf-8",
    )
    cfg = load_settings(cfg_file)
    app = create_app(settings=cfg, pipeline=_FakePipeline(cfg))

    with TestClient(app) as client:
        # /health 免鉴权
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["ok"] is True

        # 无 token / 错 token 被拦截
        assert client.post("/free").status_code == 403
        assert client.post("/free", headers={"Authorization": "Bearer wrong"}).status_code == 401

        headers = {"Authorization": "Bearer test-token-xyz"}
        # /free 鉴权通过
        f = client.post("/free", headers=headers)
        assert f.status_code == 200
        assert f.json()["code"] == 0

        # 上传提交 align 任务
        audio_bytes = b"RIFF0000WAVE"
        sub = client.post(
            "/v1/align",
            headers=headers,
            data={"mode": "align", "script_text": "测试字幕"},
            files={"audio": ("demo.wav", audio_bytes, "audio/wav")},
        )
        assert sub.status_code == 200
        task_id = sub.json()["data"]["task_id"]

        # 轮询 /status/{task_id} 直至完成
        st = None
        for _ in range(30):
            r = client.get(f"/status/{task_id}", headers=headers)
            assert r.status_code == 200
            st = r.json()
            if st["status"] == "completed":
                break
            time.sleep(0.05)
        assert st is not None and st["status"] == "completed"
        assert st["data"]["file_url"] == f"/files/{task_id}/output.srt"

        # 获取完整结果
        res = client.get(f"/v1/align/{task_id}/result", headers=headers)
        assert res.status_code == 200
        assert "测试字幕" in res.json()["srt_content"]

        # 下载文件支持 Bearer 与 ?token=
        assert client.get(f"/files/{task_id}/output.srt").status_code == 403
        assert client.get(f"/files/{task_id}/output.srt?token=wrong").status_code == 401
        dl = client.get(f"/files/{task_id}/output.srt?token=test-token-xyz")
        assert dl.status_code == 200
        assert "00:00:00,000 --> 00:00:02,000" in dl.text

        # 任务目录必须保存 input{ext} / input_script.txt / request.json 方便排查
        task_dir = cfg.subtitle_work_dir / task_id
        assert (task_dir / "input.wav").is_file()
        assert (task_dir / "input_script.txt").read_text(encoding="utf-8") == "测试字幕"
        assert (task_dir / "request.json").is_file()

        # 已完成任务调用 cancel 返回已结束
        c = client.post(f"/cancel/{task_id}", headers=headers)
        assert c.status_code == 200


def test_free_waits_for_cancelling_task_and_unloads(tmp_path: Path):
    import threading

    from subtitle_aligner.exceptions import TaskCancelledError

    entered = threading.Event()
    unload_calls = 0

    class _TrackingRegistry:
        def __init__(self):
            self.loaded = {"aligner": "mock-aligner"}

        def status(self):
            return {"loaded_models": dict(self.loaded), "low_vram_mode": False, "vram": None}

        def unload_all_models(self):
            nonlocal unload_calls
            unload_calls += 1
            self.loaded.clear()

    class _SlowCancelPipeline:
        def __init__(self, settings):
            self.settings = settings
            self.registry = _TrackingRegistry()

        def run(self, request, on_progress=None, cancel_event=None):
            entered.set()
            assert cancel_event is not None
            while not cancel_event.is_set():
                time.sleep(0.02)
            # 模拟取消后短暂收尾（150ms），触发原本的竞态窗口
            time.sleep(0.15)
            raise TaskCancelledError("任务已被用户取消。")

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
server:
  tasks_dir: "tasks"
api:
  token: "race-token"
cleanup:
  enabled: false
""",
        encoding="utf-8",
    )
    cfg = load_settings(cfg_file)
    app = create_app(settings=cfg, pipeline=_SlowCancelPipeline(cfg))
    headers = {"Authorization": "Bearer race-token"}

    with TestClient(app) as client:
        sub = client.post(
            "/v1/align",
            headers=headers,
            data={"mode": "align", "script_text": "测试竞态", "strip_all_punct": "false"},
            files={"audio": ("demo.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        assert sub.status_code == 200
        task_id = sub.json()["data"]["task_id"]
        assert entered.wait(timeout=2.0)

        # 未取消时调 /free：立即返回 freed=False, reason=task_running，不误杀
        busy = client.post("/free", headers=headers).json()["data"]
        assert busy["freed"] is False
        assert busy["reason"] == "task_running"
        assert busy["waited_for_cancel"] is False
        assert unload_calls == 0

        # 发起 /cancel 后立刻紧接着调 /free：应等待任务退出并真正卸载模型
        assert client.post(f"/cancel/{task_id}", headers=headers).status_code == 200
        freed_resp = client.post("/free", headers=headers).json()["data"]
        assert freed_resp["freed"] is True
        assert freed_resp["waited_for_cancel"] is True
        assert freed_resp["reason"] == "released_after_cancel"
        assert freed_resp["vram_idle"] is True
        assert unload_calls == 1


def test_free_returns_cancel_timeout_when_task_stuck(tmp_path: Path):
    import threading

    from subtitle_aligner.exceptions import TaskCancelledError

    entered = threading.Event()
    release = threading.Event()

    class _StuckPipeline:
        def __init__(self, settings):
            self.settings = settings
            self.registry = _FakeRegistry()

        def run(self, request, on_progress=None, cancel_event=None):
            entered.set()
            release.wait(timeout=3.0)
            raise TaskCancelledError("任务已被用户取消。")

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
server:
  tasks_dir: "tasks"
api:
  token: "stuck-token"
cleanup:
  enabled: false
""",
        encoding="utf-8",
    )
    cfg = load_settings(cfg_file)
    app = create_app(settings=cfg, pipeline=_StuckPipeline(cfg))
    headers = {"Authorization": "Bearer stuck-token"}

    with TestClient(app) as client:
        sub = client.post(
            "/v1/align",
            headers=headers,
            data={"mode": "align", "script_text": "测试超时"},
            files={"audio": ("demo.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        task_id = sub.json()["data"]["task_id"]
        assert entered.wait(timeout=2.0)
        client.post(f"/cancel/{task_id}", headers=headers)
        freed, rt = app.state.worker.free_if_idle(wait_timeout_sec=0.15)
        assert freed is False
        assert rt["freed"] is False
        assert rt["waited_for_cancel"] is True
        assert rt["reason"] == "cancel_timeout"
        release.set()


def test_upload_then_align_reuses_same_task_id(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
server:
  tasks_dir: "tasks"
api:
  token: "upload-token"
cleanup:
  enabled: false
""",
        encoding="utf-8",
    )
    cfg = load_settings(cfg_file)
    app = create_app(settings=cfg, pipeline=_FakePipeline(cfg))
    headers = {"Authorization": "Bearer upload-token"}

    with TestClient(app) as client:
        # 非法 task_id 防路径遍历
        bad = client.post(
            "/v1/upload",
            headers=headers,
            data={"task_id": "../evil"},
            files={"audio": ("demo.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        assert bad.status_code == 400

        # 不存在的 task_id 提交 align 报错 404
        missing = client.post(
            "/v1/align",
            headers=headers,
            data={"task_id": "nonexistent123", "mode": "align"},
        )
        assert missing.status_code == 404

        # 第一步：预上传音频（自动生成 task_id）
        up1 = client.post(
            "/v1/upload",
            headers=headers,
            files={"audio": ("demo.wav", b"RIFF0000WAVE", "audio/wav")},
        )
        assert up1.status_code == 200
        tid = up1.json()["data"]["task_id"]
        assert up1.json()["data"]["has_audio"] is True
        assert up1.json()["data"]["has_script"] is False

        # 第二步：携带同一 task_id 补传原稿
        up2 = client.post(
            "/v1/upload",
            headers=headers,
            data={"task_id": tid},
            files={"script": ("article.md", "测试预上传原稿".encode("utf-8"), "text/plain")},
        )
        assert up2.status_code == 200
        assert up2.json()["data"]["task_id"] == tid
        assert up2.json()["data"]["has_script"] is True

        # 此时尚未入队执行
        assert client.get(f"/status/{tid}", headers=headers).status_code == 404

        # 第三步：仅传 task_id + mode 触发执行，复用同一个 tasks/<tid>/ 目录
        sub = client.post(
            "/v1/align",
            headers=headers,
            data={"task_id": tid, "mode": "align"},
        )
        assert sub.status_code == 200
        assert sub.json()["data"]["task_id"] == tid

        st = None
        for _ in range(30):
            r = client.get(f"/status/{tid}", headers=headers)
            assert r.status_code == 200
            st = r.json()
            if st["status"] == "completed":
                break
            time.sleep(0.05)
        assert st is not None and st["status"] == "completed"

        # 所有输入/元数据/产物全部在同一个 tasks/<tid>/ 下
        task_dir = cfg.subtitle_work_dir / tid
        for name in ("input.wav", "input_script.txt", "upload_meta.json", "request.json", "output.srt", "words.json", "summary.json"):
            assert (task_dir / name).is_file(), f"Missing {name} in {task_dir}"
