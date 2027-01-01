"""API 安全认证模块（Bearer Token 鉴权）。

- 令牌来源：优先读取环境变量 ``SUBTITLE_API_TOKEN``，否则读取 ``config.yaml`` 的 ``api.token``。
- 若两者均为空，则跳过鉴权（仅限本机/内网调试）；公网部署务必配置强随机令牌。
- 业务/调度接口仅接受 ``Authorization: Bearer <token>`` 请求头。
- 文件下载接口（``/files/...``）额外允许 ``?token=<token>`` 查询参数。
- 使用 ``hmac.compare_digest`` 进行常量时间比对，不在日志中输出提交的令牌内容。
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger(__name__)
_bearer_scheme = HTTPBearer(auto_error=False)


def _token_matches(provided: str, expected: str) -> bool:
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _raise_missing() -> None:
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not authenticated")


def _raise_invalid() -> None:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _client_label(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def verify_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> str | None:
    expected: str = getattr(request.app.state.settings, "api_token", "") or ""
    if not expected:
        return None
    if credentials is None or not credentials.credentials:
        logger.warning("Missing Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
        _raise_missing()
    if credentials.scheme.lower() != "bearer" or not _token_matches(credentials.credentials, expected):
        logger.warning("Invalid Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
        _raise_invalid()
    return credentials.credentials


def verify_media_token(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    token: str | None = Query(default=None, description="可选查询参数令牌（供直链下载）"),
) -> str | None:
    expected: str = getattr(request.app.state.settings, "api_token", "") or ""
    if not expected:
        return None
    if credentials is not None and credentials.credentials:
        if credentials.scheme.lower() != "bearer" or not _token_matches(credentials.credentials, expected):
            logger.warning("Invalid media Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
            _raise_invalid()
        return credentials.credentials
    if token:
        if not _token_matches(token, expected):
            logger.warning("Invalid media query token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
            _raise_invalid()
        return token
    logger.warning("Missing media token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
    _raise_missing()
