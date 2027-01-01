"""系统级路由：健康检查与显存释放。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from subtitle_aligner.api.schemas import HealthResponse, StandardEnvelope
from subtitle_aligner.api.security import verify_token

router = APIRouter(tags=["系统"])


@router.get(
    "/health",
    summary="健康检查",
    response_model=HealthResponse,
    description="检查服务是否在线、队列水位及当前模型/显存驻留状态。",
)
def health(request: Request) -> dict:
    rt = request.app.state.worker.get_runtime_state()
    return {
        "ok": True,
        "service": "subtitle-aligner",
        "vram_idle": rt["vram_idle"],
        "active_task_id": rt["active_task_id"],
        "queue_size": rt["queue_size"],
        "loaded_models": rt["loaded_models"],
        "vram": rt["vram"],
    }


@router.post(
    "/free",
    summary="显式卸载模型并释放显存",
    response_model=StandardEnvelope,
    description="无活跃任务时立即卸载全部模型归还显存；执行中任务不会被误杀（若正在取消中最多等待 10s 等其退出后再卸载），如需强行中止请调用 `POST /cancel/{task_id}`。",
)
def free_memory(request: Request, _token=Depends(verify_token)) -> dict:
    freed, rt = request.app.state.worker.free_if_idle()
    if freed:
        msg = (
            f"已等待取消任务退出（{rt.get('wait_sec', 0)}s）并卸载全部模型，显存已归还"
            if rt.get("waited_for_cancel")
            else "已卸载全部模型，显存已归还"
        )
    elif rt.get("reason") == "cancel_timeout":
        msg = f"取消中的任务 {rt['active_task_id']} 在 {rt.get('wait_sec', 0)}s 内未退出，暂未释放显存"
    else:
        msg = f"任务 {rt['active_task_id']} 执行中，未释放显存（完成后或调用 /cancel 可释放）"
    return {"status": "success", "code": 0, "message": msg, "data": rt}
