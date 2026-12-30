"""Official Feishu OAuth 2.0 Device Authorization Grant (RFC 8628) client & identity resolver."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from .auth import KnowledgerAuthError


DEFAULT_FEISHU_ACCOUNTS_BASE = "https://accounts.feishu.cn"
DEFAULT_FEISHU_OPEN_API_BASE = "https://open.feishu.cn"
DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"


def _default_transport(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            status = resp.status
    except urllib.error.HTTPError as err:
        raw = err.read()
        status = err.code
    except OSError as exc:
        raise KnowledgerAuthError(
            503,
            "feishu_oauth_unavailable",
            message=f"Unable to reach Feishu OAuth service: {type(exc).__name__}",
        ) from None
    try:
        parsed = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    return status, parsed


class FeishuDeviceOAuthClient:
    """RFC 8628 Device Flow client against Feishu accounts.feishu.cn / open.feishu.cn."""

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        *,
        tenant_id: str | None = None,
        accounts_base: str = DEFAULT_FEISHU_ACCOUNTS_BASE,
        open_api_base: str = DEFAULT_FEISHU_OPEN_API_BASE,
        scope: str = "",
        transport: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    ) -> None:
        self.app_id = app_id.strip()
        self.app_secret = app_secret.strip()
        self.tenant_id = (tenant_id or "").strip() or None
        self.accounts_base = accounts_base.rstrip("/")
        self.open_api_base = open_api_base.rstrip("/")
        self.scope = (scope or "").strip()
        self.transport = transport or _default_transport

    def _basic_auth_header(self) -> str:
        raw = f"{self.app_id}:{self.app_secret}".encode("utf-8")
        return "Basic " + base64.b64encode(raw).decode("ascii")

    def start_device_authorization(self) -> dict[str, Any]:
        params = {"client_id": self.app_id}
        if self.scope:
            params["scope"] = self.scope
        body = urllib.parse.urlencode(params).encode("utf-8")
        headers = {
            "Authorization": self._basic_auth_header(),
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }
        url = f"{self.accounts_base}/oauth/v1/device_authorization"
        status, data = self.transport("POST", url, headers=headers, body=body)
        if status >= 400 or not data.get("device_code") or not data.get("user_code"):
            err_code = data.get("error") or "feishu_device_start_failed"
            desc = data.get("error_description") or data.get("msg") or f"Feishu device authorization failed (HTTP {status})."
            raise KnowledgerAuthError(502, str(err_code), message=str(desc))
        verify_uri = str(data.get("verification_uri") or "")
        verify_complete = str(data.get("verification_uri_complete") or verify_uri)
        return {
            "device_code": str(data["device_code"]),
            "user_code": str(data["user_code"]),
            "verification_uri": verify_uri,
            "verification_uri_complete": verify_complete,
            "expires_in": max(60, int(data.get("expires_in") or 600)),
            "interval": max(1, int(data.get("interval") or 5)),
        }

    def poll_device_token(self, feishu_device_code: str) -> dict[str, Any]:
        body = urllib.parse.urlencode({
            "grant_type": DEVICE_GRANT_TYPE,
            "device_code": feishu_device_code,
            "client_id": self.app_id,
            "client_secret": self.app_secret,
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }
        url = f"{self.open_api_base}/open-apis/authen/v2/oauth/token"
        status, data = self.transport("POST", url, headers=headers, body=body)
        if status == 200 and data.get("access_token"):
            return {
                "status": "approved",
                "access_token": str(data["access_token"]),
                "expires_in": int(data.get("expires_in") or 7200),
            }
        err = str(data.get("error") or "").strip().lower()
        code = data.get("code")
        desc = str(data.get("error_description") or data.get("msg") or err or "Feishu device token exchange failed.")
        if err == "authorization_pending":
            return {"status": "pending", "slow_down": False}
        if err == "slow_down" or code == 20095:
            return {"status": "pending", "slow_down": True}
        if err == "access_denied":
            raise KnowledgerAuthError(403, "access_denied", message="用户在飞书端拒绝了此次授权请求。")
        if err in ("expired_token", "invalid_grant") or code == 20079:
            raise KnowledgerAuthError(400, "expired_token", message="飞书授权码已过期或失效，请重新发起登录。")
        raise KnowledgerAuthError(502, err or "feishu_token_exchange_failed", message=desc)

    def fetch_user_info(self, user_access_token: str) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {user_access_token}",
            "Accept": "application/json",
        }
        url = f"{self.open_api_base}/open-apis/authen/v1/user_info"
        status, data = self.transport("GET", url, headers=headers, body=None)
        payload = data.get("data") if isinstance(data.get("data"), dict) else data
        open_id = str((payload or {}).get("open_id") or "").strip()
        if status >= 400 or (data.get("code") not in (None, 0)) or not open_id:
            raise KnowledgerAuthError(
                502,
                "feishu_user_info_failed",
                message=str(data.get("msg") or "Failed to verify Feishu user identity."),
            )
        return {
            "open_id": open_id,
            "union_id": str(payload.get("union_id") or "").strip(),
            "name": str(payload.get("name") or payload.get("en_name") or "").strip(),
            "email": str(payload.get("email") or payload.get("enterprise_email") or "").strip(),
            "tenant_key": str(payload.get("tenant_key") or "").strip() or None,
        }


def resolve_bound_feishu_user(
    connection,
    store,
    *,
    app_id: str,
    open_id: str,
    tenant_key: str | None = None,
    expected_tenant_id: str | None = None,
) -> dict[str, Any]:
    """Strictly resolve a verified Feishu open_id to an existing bound internal user via team_feishu_identities."""
    if expected_tenant_id and tenant_key and tenant_key != expected_tenant_id:
        raise KnowledgerAuthError(
            403,
            "feishu_tenant_mismatch",
            message="当前飞书账号不属于该工作空间绑定的企业租户。",
        )
    rows = connection.execute(
        """
        SELECT DISTINCT user_id, tenant_id
        FROM team_feishu_identities
        WHERE app_id = ? AND open_id = ?
        """,
        (app_id, open_id),
    ).fetchall()
    if not rows:
        prefix = open_id[:10] + ("..." if len(open_id) > 10 else "")
        raise KnowledgerAuthError(
            403,
            "feishu_user_not_bound",
            message=f"该飞书账号（{prefix}）尚未绑定到系统成员，请联系团队管理员完成飞书身份绑定。",
        )
    effective_tenant = expected_tenant_id or tenant_key
    if effective_tenant:
        matched = [r for r in rows if r["tenant_id"] == effective_tenant]
        if not matched:
            raise KnowledgerAuthError(
                403,
                "feishu_tenant_mismatch",
                message="当前飞书租户与系统已绑定租户不匹配。",
            )
        rows = matched
    user_ids = sorted({r["user_id"] for r in rows})
    if len(user_ids) != 1:
        raise KnowledgerAuthError(
            409,
            "feishu_identity_ambiguous",
            message="该飞书身份在库中存在多个冲突映射，请管理员核查 team_feishu_identities。",
        )
    actor = store.actor_by_id(connection, user_ids[0])
    return {**actor, "is_admin": bool(actor["is_admin"]), "open_id": open_id}


def configured_feishu_oauth() -> FeishuDeviceOAuthClient | None:
    app_id = os.environ.get("FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        return None
    tenant_id = os.environ.get("HARNESS_FEISHU_TENANT", "").strip() or None
    accounts_base = os.environ.get("FEISHU_ACCOUNTS_BASE", DEFAULT_FEISHU_ACCOUNTS_BASE).strip() or DEFAULT_FEISHU_ACCOUNTS_BASE
    open_api_base = os.environ.get("FEISHU_OPEN_API_BASE", DEFAULT_FEISHU_OPEN_API_BASE).strip() or DEFAULT_FEISHU_OPEN_API_BASE
    scope = os.environ.get("FEISHU_OAUTH_SCOPE", "").strip()
    return FeishuDeviceOAuthClient(
        app_id=app_id,
        app_secret=app_secret,
        tenant_id=tenant_id,
        accounts_base=accounts_base,
        open_api_base=open_api_base,
        scope=scope,
    )
