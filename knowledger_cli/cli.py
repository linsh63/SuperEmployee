"""Stateless Knowledger CLI (lark-cli-inspired Split-Flow auth, 0600 creds, zero local DB)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, TextIO


DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
EXIT_OK = 0
EXIT_ERROR = 1


def _config_dir() -> Path:
    override = os.environ.get("KNOWLEDGER_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "knowledger"


def _credentials_path() -> Path:
    return _config_dir() / "credentials.json"


def _load_credentials() -> dict[str, Any] | None:
    path = _credentials_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _save_credentials(payload: dict[str, Any]) -> Path:
    cfg_dir = _config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(cfg_dir, 0o700)
        except OSError:
            pass
    path = _credentials_path()
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if os.name == "posix":
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
        finally:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    else:
        path.write_text(serialized, encoding="utf-8")
    return path


def _delete_credentials() -> bool:
    path = _credentials_path()
    if path.exists():
        path.unlink()
        return True
    return False


def _resolve_server_url(explicit: str | None, creds: dict[str, Any] | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    env_url = os.environ.get("KNOWLEDGER_SERVER_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    if creds and isinstance(creds.get("server_url"), str) and creds["server_url"].strip():
        return creds["server_url"].strip().rstrip("/")
    return DEFAULT_SERVER_URL


def _resolve_token(explicit: str | None, creds: dict[str, Any] | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    env_tok = os.environ.get("KNOWLEDGER_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if creds and isinstance(creds.get("token"), str) and creds["token"].strip():
        return creds["token"].strip()
    return None


def _emit(payload: dict[str, Any], *, as_json: bool, stdout: TextIO) -> None:
    if as_json:
        stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return
    if not payload.get("ok"):
        err = payload.get("error") or {}
        msg = err.get("message") or err.get("code") or "Request failed"
        stdout.write(f"Error [{err.get('code', 'error')}]: {msg}\n")
        if err.get("hint"):
            stdout.write(f"Hint: {err['hint']}\n")
        return
    stdout.write(json.dumps(payload.get("data"), ensure_ascii=False, indent=2) + "\n")


def _http_request(
    client,
    method: str,
    server_url: str,
    api_path: str,
    *,
    token: str | None = None,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    url = f"{server_url}/api/v1/knowledger{api_path}"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    clean_params = None
    if params:
        clean_params = {k: v for k, v in params.items() if v is not None and v != []}
    resp = client.request(method, url, headers=headers, json=json_body, params=clean_params)
    try:
        body = resp.json()
    except ValueError:
        body = {"ok": False, "error": {"code": "invalid_response", "message": f"HTTP {resp.status_code}"}}
    if not isinstance(body, dict):
        body = {"ok": False, "error": {"code": "invalid_response", "message": f"HTTP {resp.status_code}"}}
    return resp.status_code, body


class _UrllibResponse:
    def __init__(self, status_code: int, raw: bytes) -> None:
        self.status_code = status_code
        self._raw = raw

    def json(self) -> Any:
        return json.loads(self._raw.decode("utf-8"))


class _UrllibClient:
    """Zero-dependency stdlib HTTP client so knowledger CLI runs on any stock python3."""

    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json: Any = None,
        params: dict[str, Any] | None = None,
    ) -> _UrllibResponse:
        import urllib.error
        import urllib.parse
        import urllib.request

        if params:
            pairs: list[tuple[str, str]] = []
            for k, v in params.items():
                if isinstance(v, (list, tuple)):
                    for item in v:
                        pairs.append((str(k), str(item)))
                else:
                    pairs.append((str(k), str(v)))
            if pairs:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{urllib.parse.urlencode(pairs)}"
        req_headers = dict(headers or {})
        data: bytes | None = None
        if json is not None:
            import json as _json
            data = _json.dumps(json, ensure_ascii=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return _UrllibResponse(resp.status, resp.read())
        except urllib.error.HTTPError as err:
            return _UrllibResponse(err.code, err.read())

    def close(self) -> None:
        return None


def _make_client(http_client):
    if http_client is not None:
        return http_client, False
    try:
        import httpx
        return httpx.Client(timeout=60.0), True
    except ImportError:
        return _UrllibClient(timeout=60.0), True


def _require_auth(args, *, as_json: bool, stdout: TextIO) -> tuple[str, str] | None:
    creds = _load_credentials()
    server_url = _resolve_server_url(getattr(args, "server", None), creds)
    token = _resolve_token(getattr(args, "token", None), creds)
    if not token:
        _emit(
            {
                "ok": False,
                "error": {
                    "code": "not_authenticated",
                    "message": "Not logged in to Knowledger.",
                    "hint": f"knowledger auth login --server {server_url} --domain all --no-wait --json",
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return None
    return server_url, token


def _cmd_auth_login(args, client, stdout: TextIO, stderr: TextIO) -> int:
    as_json = bool(args.json)
    creds = _load_credentials()
    server_url = _resolve_server_url(args.server, creds)

    # Mode A: Direct PAT import (--token or --token-stdin), never echoed back.
    raw_pat = args.token
    if args.token_stdin:
        raw_pat = sys.stdin.readline().strip()
    if raw_pat:
        status, body = _http_request(client, "GET", server_url, "/auth/whoami", token=raw_pat)
        if status >= 400 or not body.get("ok"):
            _emit(body, as_json=as_json, stdout=stdout)
            return EXIT_ERROR
        info = body["data"]
        saved = _save_credentials({
            "server_url": server_url,
            "token": raw_pat,
            "token_id": info.get("token_id"),
            "user": info.get("user"),
            "scopes": info.get("scopes") or [],
            "team_id": info.get("team_id"),
            "project_ids": info.get("token_project_ids"),
            "expires_at": info.get("expires_at"),
            "label": info.get("label") or args.label,
        })
        _emit(
            {
                "ok": True,
                "data": {
                    "logged_in": True,
                    "server_url": server_url,
                    "identity": info.get("identity", "user"),
                    "user": info.get("user"),
                    "scopes": info.get("scopes") or [],
                    "team_id": info.get("team_id"),
                    "effective_project_ids": info.get("effective_project_ids") or [],
                    "credentials_file": str(saved),
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return EXIT_OK

    # Mode B: Split-Flow Step 2 (--device-code <code>).
    if args.device_code:
        status, body = _http_request(
            client,
            "POST",
            server_url,
            "/auth/device/token",
            json_body={"device_code": args.device_code},
        )
        if status == 202:
            _emit(body, as_json=as_json, stdout=stdout)
            return EXIT_OK
        if status >= 400 or not body.get("ok"):
            _emit(body, as_json=as_json, stdout=stdout)
            return EXIT_ERROR
        ex = body["data"]
        access_token = ex.get("access_token") or ""
        if not access_token:
            _emit(
                {"ok": False, "error": {"code": "empty_token", "message": "Server did not return an access token."}},
                as_json=as_json,
                stdout=stdout,
            )
            return EXIT_ERROR
        saved = _save_credentials({
            "server_url": server_url,
            "token": access_token,
            "token_id": ex.get("token_id"),
            "user": ex.get("user"),
            "scopes": ex.get("scopes") or [],
            "team_id": ex.get("team_id"),
            "project_ids": ex.get("project_ids"),
            "expires_at": ex.get("expires_at"),
            "label": args.label,
        })
        # SECURITY: NEVER echo access_token or raw token prefix to stdout!
        _emit(
            {
                "ok": True,
                "data": {
                    "logged_in": True,
                    "status": "approved",
                    "server_url": server_url,
                    "token_id": ex.get("token_id"),
                    "user": ex.get("user"),
                    "scopes": ex.get("scopes") or [],
                    "team_id": ex.get("team_id"),
                    "project_ids": ex.get("project_ids"),
                    "expires_at": ex.get("expires_at"),
                    "credentials_file": str(saved),
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return EXIT_OK

    # Mode C: Split-Flow Step 1 (--no-wait) or 1-step interactive polling (default when human runs in terminal).
    domains = list(args.domain or [])
    scopes = list(args.scope or [])
    if not domains and not scopes:
        domains = ["all"]
    payload: dict[str, Any] = {"label": args.label}
    if domains:
        payload["domains"] = domains
    if scopes:
        payload["scopes"] = scopes
    status, body = _http_request(client, "POST", server_url, "/auth/device/start", json_body=payload)
    if status >= 400 or not body.get("ok"):
        _emit(body, as_json=as_json, stdout=stdout)
        return EXIT_ERROR
    data = dict(body["data"])
    data["server_url"] = server_url
    data["next_step"] = (
        f"knowledger auth login --server {server_url} --device-code {data['device_code']} --json"
    )
    if args.no_wait:
        _emit({"ok": True, "data": data}, as_json=as_json, stdout=stdout)
        return EXIT_OK

    # Interactive polling mode: show Feishu/verify link on stderr, wait for approval, then save 0600 credentials!
    stderr.write(f"请在浏览器或飞书中打开链接完成授权：\n  {data['verification_url']}\n")
    stderr.write(f"授权码：{data['user_code']}（等待确认中...）\n")
    stderr.flush()
    interval = float(args.poll_interval) if args.poll_interval is not None else float(data.get("interval") or 3)
    deadline = time.monotonic() + float(data.get("expires_in") or 600)
    dev_code = data["device_code"]
    while True:
        if time.monotonic() >= deadline:
            _emit(
                {"ok": False, "error": {"code": "expired_token", "message": "Authorization timed out. Re-run knowledger auth login."}},
                as_json=as_json,
                stdout=stdout,
            )
            return EXIT_ERROR
        time.sleep(max(0.0, interval))
        p_status, p_body = _http_request(
            client, "POST", server_url, "/auth/device/token", json_body={"device_code": dev_code},
        )
        if p_status == 202:
            if (p_body.get("data") or {}).get("slow_down"):
                interval += 2.0
            continue
        if p_status >= 400 or not p_body.get("ok"):
            _emit(p_body, as_json=as_json, stdout=stdout)
            return EXIT_ERROR
        ex = p_body["data"]
        access_token = ex.get("access_token") or ""
        if not access_token:
            _emit(
                {"ok": False, "error": {"code": "empty_token", "message": "Server did not return an access token."}},
                as_json=as_json,
                stdout=stdout,
            )
            return EXIT_ERROR
        saved = _save_credentials({
            "server_url": server_url,
            "token": access_token,
            "token_id": ex.get("token_id"),
            "user": ex.get("user"),
            "scopes": ex.get("scopes") or [],
            "team_id": ex.get("team_id"),
            "project_ids": ex.get("project_ids"),
            "expires_at": ex.get("expires_at"),
            "label": args.label,
        })
        _emit(
            {
                "ok": True,
                "data": {
                    "logged_in": True,
                    "status": "approved",
                    "provider": data.get("provider", "local"),
                    "server_url": server_url,
                    "token_id": ex.get("token_id"),
                    "user": ex.get("user"),
                    "scopes": ex.get("scopes") or [],
                    "team_id": ex.get("team_id"),
                    "project_ids": ex.get("project_ids"),
                    "expires_at": ex.get("expires_at"),
                    "credentials_file": str(saved),
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return EXIT_OK


def _cmd_auth_status(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    creds = _load_credentials()
    server_url = _resolve_server_url(args.server, creds)
    token = _resolve_token(None, creds)
    if not token:
        _emit(
            {
                "ok": True,
                "data": {
                    "logged_in": False,
                    "verified": False,
                    "server_url": server_url,
                    "hint": f"knowledger auth login --server {server_url} --domain all --no-wait --json",
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return EXIT_OK
    if not args.verify:
        _emit(
            {
                "ok": True,
                "data": {
                    "logged_in": True,
                    "verified": False,
                    "server_url": server_url,
                    "user": (creds or {}).get("user"),
                    "scopes": (creds or {}).get("scopes") or [],
                    "team_id": (creds or {}).get("team_id"),
                    "project_ids": (creds or {}).get("project_ids"),
                    "expires_at": (creds or {}).get("expires_at"),
                },
            },
            as_json=as_json,
            stdout=stdout,
        )
        return EXIT_OK
    status, body = _http_request(client, "GET", server_url, "/auth/status", token=token)
    if status >= 400 or not body.get("ok"):
        _emit(body, as_json=as_json, stdout=stdout)
        return EXIT_ERROR
    data = dict(body["data"])
    data.pop("token_prefix", None)
    data["logged_in"] = True
    data["server_url"] = server_url
    _emit({"ok": True, "data": data}, as_json=as_json, stdout=stdout)
    return EXIT_OK


def _cmd_whoami(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    status, body = _http_request(client, "GET", server_url, "/auth/whoami", token=token)
    if status >= 400 or not body.get("ok"):
        _emit(body, as_json=as_json, stdout=stdout)
        return EXIT_ERROR
    data = dict(body["data"])
    data.pop("token_prefix", None)
    data["server_url"] = server_url
    _emit({"ok": True, "data": data}, as_json=as_json, stdout=stdout)
    return EXIT_OK


def _cmd_auth_logout(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    creds = _load_credentials()
    server_url = _resolve_server_url(args.server, creds)
    token = _resolve_token(None, creds)
    revoked_remote = False
    if token:
        try:
            status, body = _http_request(client, "POST", server_url, "/auth/logout", token=token)
            revoked_remote = status < 400 and bool(body.get("ok"))
        except Exception:
            revoked_remote = False
    removed_local = _delete_credentials()
    _emit(
        {
            "ok": True,
            "data": {
                "loggedOut": bool(revoked_remote or removed_local),
                "revokedRemote": revoked_remote,
                "removedLocalCredentials": removed_local,
            },
        },
        as_json=as_json,
        stdout=stdout,
    )
    return EXIT_OK


def _cmd_ask(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    body_in: dict[str, Any] = {
        "question": args.question,
        "evidence_mode": args.mode,
    }
    if args.project:
        body_in["project_ids"] = args.project
    if args.team:
        body_in["team_id"] = args.team
    if args.as_of:
        body_in["as_of"] = args.as_of
    status, body = _http_request(client, "POST", server_url, "/ask", token=token, json_body=body_in)
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _cmd_brief(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    body_in: dict[str, Any] = {
        "topic": args.topic,
        "limit": args.limit,
    }
    if args.project:
        body_in["project_ids"] = args.project
    if args.team:
        body_in["team_id"] = args.team
    if args.as_of:
        body_in["as_of"] = args.as_of
    status, body = _http_request(client, "POST", server_url, "/brief", token=token, json_body=body_in)
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _cmd_space_list(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    params: dict[str, Any] = {"limit": args.limit}
    if args.team:
        params["team_id"] = args.team
    if args.project:
        params["project_id"] = args.project
    if args.query:
        params["query"] = args.query
    if args.kind:
        params["kind"] = args.kind
    status, body = _http_request(client, "GET", server_url, "/space/files", token=token, params=params)
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _cmd_space_read(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    params = {"offset": args.offset, "max_chars": args.max_chars}
    status, body = _http_request(
        client, "GET", server_url, f"/space/files/{args.item_id}", token=token, params=params,
    )
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _cmd_governance_stale(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    params: dict[str, Any] = {}
    if args.team:
        params["team_id"] = args.team
    if args.project:
        params["project_id"] = args.project
    status, body = _http_request(client, "GET", server_url, "/governance/stale", token=token, params=params)
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _cmd_audit(args, client, stdout: TextIO) -> int:
    as_json = bool(args.json)
    auth = _require_auth(args, as_json=as_json, stdout=stdout)
    if auth is None:
        return EXIT_ERROR
    server_url, token = auth
    status, body = _http_request(client, "GET", server_url, "/audit", token=token, params={"limit": args.limit})
    _emit(body, as_json=as_json, stdout=stdout)
    return EXIT_OK if (status < 400 and body.get("ok")) else EXIT_ERROR


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knowledger",
        description="Knowledger stateless CLI: trustworthy enterprise QA, Fact Briefs, and Space files over live ACL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # auth
    p_auth = sub.add_parser("auth", help="Manage Knowledger Split-Flow device auth and scoped tokens")
    auth_sub = p_auth.add_subparsers(dest="auth_command", required=True)

    p_login = auth_sub.add_parser("login", help="Authorize Knowledger CLI via Split-Flow device login or scoped token")
    p_login.add_argument("--server", default=None, help="Knowledger server base URL")
    p_login.add_argument("--domain", action="append", help="Permission domain (all, qa, brief, space, governance)")
    p_login.add_argument("--scope", action="append", help="Explicit scope (qa:read, brief:read, space:read, governance:read)")
    p_login.add_argument("--label", default="knowledger-cli", help="Token label shown in audit logs")
    p_login.add_argument("--no-wait", action="store_true", help="Step 1 of Split-Flow: return device_code & Feishu verification_url immediately")
    p_login.add_argument("--device-code", default=None, help="Step 2 of Split-Flow: exchange approved device_code for scoped token")
    p_login.add_argument("--poll-interval", type=float, default=None, help="Override polling interval in seconds when waiting interactively")
    p_login.add_argument("--token", default=None, help="Import an existing knw_ scoped token directly")
    p_login.add_argument("--token-stdin", action="store_true", help="Read knw_ scoped token from stdin")
    p_login.add_argument("--json", action="store_true", help="Emit machine-readable JSON envelope")

    p_status = auth_sub.add_parser("status", help="Inspect local Knowledger auth state")
    p_status.add_argument("--server", default=None)
    p_status.add_argument("--verify", action="store_true", help="Verify token live against Knowledger backend")
    p_status.add_argument("--json", action="store_true")

    p_logout = auth_sub.add_parser("logout", help="Revoke active token on server and delete local credentials")
    p_logout.add_argument("--server", default=None)
    p_logout.add_argument("--json", action="store_true")

    # whoami
    p_who = sub.add_parser("whoami", help="Verify live Knowledger identity, scopes, and authorized projects")
    p_who.add_argument("--server", default=None)
    p_who.add_argument("--json", action="store_true")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a verified knowledge question with citations and refusal guardrails")
    p_ask.add_argument("question", help="Business question to verify")
    p_ask.add_argument("--project", action="append", help="Target project ID (repeatable)")
    p_ask.add_argument("--team", default=None, help="Optional team ID")
    p_ask.add_argument("--as-of", default=None, help="Optional ISO-8601 historical timestamp with timezone")
    p_ask.add_argument("--mode", choices=("governed", "records"), default="governed")
    p_ask.add_argument("--server", default=None)
    p_ask.add_argument("--json", action="store_true")

    # brief
    p_brief = sub.add_parser("brief", help="Fetch a structured Fact Brief (verified facts + superseded traps + stakeholders)")
    p_brief.add_argument("topic", help="Topic to assemble verified facts for (e.g. for PPT/doc agents)")
    p_brief.add_argument("--project", action="append", help="Target project ID (repeatable)")
    p_brief.add_argument("--team", default=None, help="Optional team ID")
    p_brief.add_argument("--as-of", default=None, help="Optional ISO-8601 historical timestamp with timezone")
    p_brief.add_argument("--limit", type=int, default=8)
    p_brief.add_argument("--server", default=None)
    p_brief.add_argument("--json", action="store_true")

    # space
    p_space = sub.add_parser("space", help="Browse and read permission-filtered Space files with live freshness tags")
    space_sub = p_space.add_subparsers(dest="space_command", required=True)

    p_slist = space_sub.add_parser("list", help="List accessible Space files with governance freshness status")
    p_slist.add_argument("--team", default=None)
    p_slist.add_argument("--project", action="append")
    p_slist.add_argument("--query", default=None)
    p_slist.add_argument("--kind", default=None)
    p_slist.add_argument("--limit", type=int, default=30)
    p_slist.add_argument("--server", default=None)
    p_slist.add_argument("--json", action="store_true")

    p_sread = space_sub.add_parser("read", help="Read one accessible Space file with live governance warnings")
    p_sread.add_argument("item_id", help="Space item ID")
    p_sread.add_argument("--offset", type=int, default=0)
    p_sread.add_argument("--max-chars", type=int, default=12000)
    p_sread.add_argument("--server", default=None)
    p_sread.add_argument("--json", action="store_true")

    # governance
    p_gov = sub.add_parser("governance", help="Inspect live document freshness and governance alerts (read-only)")
    gov_sub = p_gov.add_subparsers(dest="gov_command", required=True)
    p_stale = gov_sub.add_parser("stale", help="List stale/superseded/conflicting Space documents")
    p_stale.add_argument("--team", default=None)
    p_stale.add_argument("--project", action="append")
    p_stale.add_argument("--server", default=None)
    p_stale.add_argument("--json", action="store_true")

    # audit
    p_audit = sub.add_parser("audit", help="View recent external Knowledger CLI/MCP audit log entries")
    p_audit.add_argument("--limit", type=int, default=50)
    p_audit.add_argument("--server", default=None)
    p_audit.add_argument("--json", action="store_true")

    return parser


def main(
    argv: list[str] | None = None,
    *,
    http_client: Any = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR

    client, owns_client = _make_client(http_client)
    try:
        if args.command == "auth":
            if args.auth_command == "login":
                return _cmd_auth_login(args, client, out, err)
            if args.auth_command == "status":
                return _cmd_auth_status(args, client, out)
            if args.auth_command == "logout":
                return _cmd_auth_logout(args, client, out)
        if args.command == "whoami":
            return _cmd_whoami(args, client, out)
        if args.command == "ask":
            return _cmd_ask(args, client, out)
        if args.command == "brief":
            return _cmd_brief(args, client, out)
        if args.command == "space":
            if args.space_command == "list":
                return _cmd_space_list(args, client, out)
            if args.space_command == "read":
                return _cmd_space_read(args, client, out)
        if args.command == "governance":
            if args.gov_command == "stale":
                return _cmd_governance_stale(args, client, out)
        if args.command == "audit":
            return _cmd_audit(args, client, out)
        _emit({"ok": False, "error": {"code": "unknown_command", "message": "Unknown command."}}, as_json=True, stdout=out)
        return EXIT_ERROR
    except Exception as exc:
        as_json = bool(getattr(args, "json", False))
        _emit(
            {"ok": False, "error": {"code": "transport_error", "message": f"{type(exc).__name__}: {exc}"}},
            as_json=as_json,
            stdout=out,
        )
        return EXIT_ERROR
    finally:
        if owns_client and hasattr(client, "close"):
            client.close()
