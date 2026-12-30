"""lark-cli-inspired scoped token & split-flow device authorization with live ACL enforcement."""

from __future__ import annotations

from dataclasses import dataclass
import json
from secrets import choice, token_urlsafe
from time import time
from typing import Any

from harness.backend.store import StoreError, identifier, token_digest
from harness.backend.teams import team_role


TOKEN_PREFIX = "knw_"
DEFAULT_TOKEN_TTL_SECONDS = 30 * 86400
MAX_TOKEN_TTL_SECONDS = 180 * 86400
DEVICE_CODE_TTL_SECONDS = 600

READ_ONLY_SCOPES: tuple[str, ...] = (
    "qa:read",
    "brief:read",
    "space:read",
    "governance:read",
)

# Knowledger external boundary is strictly read-only; all writes stay inside the internal Workbench.
VALID_SCOPES: frozenset[str] = frozenset(READ_ONLY_SCOPES)

DOMAIN_SCOPES: dict[str, tuple[str, ...]] = {
    "all": READ_ONLY_SCOPES,
    "qa": ("qa:read",),
    "brief": ("qa:read", "brief:read"),
    "space": ("space:read",),
    "governance": ("governance:read",),
}

_USER_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


class KnowledgerAuthError(StoreError):
    """Structured lark-cli-style authorization error with machine-readable missing_scopes and hint."""

    def __init__(
        self,
        status: int,
        code: str,
        *,
        message: str = "",
        missing_scopes: list[str] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(status, code)
        self.message = message or code
        self.missing_scopes = list(missing_scopes or [])
        self.hint = hint

    def to_error_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.missing_scopes:
            payload["missing_scopes"] = self.missing_scopes
        if self.hint:
            payload["hint"] = self.hint
        return payload


@dataclass(frozen=True)
class AuthContext:
    actor: dict[str, Any]
    token_id: str | None
    scopes: frozenset[str]
    allowed_projects: frozenset[str] | None
    team_id: str | None
    is_scoped_token: bool
    token_prefix: str | None = None
    label: str = ""
    expires_at: float | None = None


def resolve_requested_scopes(
    *,
    scopes: list[str] | None = None,
    domains: list[str] | None = None,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for dom in domains or []:
        for part in str(dom).split(","):
            key = part.strip().lower()
            if not key:
                continue
            if key not in DOMAIN_SCOPES:
                raise KnowledgerAuthError(
                    422,
                    "invalid_domain",
                    message=f"Unknown domain '{key}'. Allowed: {', '.join(sorted(DOMAIN_SCOPES))}",
                )
            for sc in DOMAIN_SCOPES[key]:
                if sc not in seen:
                    seen.add(sc)
                    out.append(sc)
    for raw in scopes or []:
        for part in str(raw).replace(",", " ").split():
            sc = part.strip().lower()
            if not sc:
                continue
            if sc not in VALID_SCOPES:
                raise KnowledgerAuthError(
                    422,
                    "invalid_scope",
                    message=f"Unknown scope '{sc}'. Allowed: {', '.join(sorted(VALID_SCOPES))}",
                )
            if sc not in seen:
                seen.add(sc)
                out.append(sc)
    if not out:
        raise KnowledgerAuthError(
            422,
            "scope_required",
            message="At least one scope or domain must be specified.",
            hint="knowledger auth login --domain all --no-wait --json",
        )
    return out


def _team_project_ids(connection, team_id: str) -> frozenset[str]:
    return frozenset(row[0] for row in connection.execute(
        """
        SELECT shared_project_id FROM teams WHERE id = ?
        UNION ALL SELECT project_id FROM team_projects WHERE team_id = ? AND archived_at IS NULL
        """,
        (team_id, team_id),
    ))


def _generate_user_code() -> str:
    return "KNW-" + "".join(choice(_USER_CODE_ALPHABET) for _ in range(4))


class KnowledgerAuthService:
    """Manages Knowledger scoped tokens, Feishu/local split-flow device login, live ACL intersection, and audit logs."""

    def __init__(self, store, *, clock=time, feishu_oauth=None) -> None:
        self.store = store
        self.clock = clock
        self.feishu_oauth = feishu_oauth

    def _validate_grant_scope(
        self,
        connection,
        actor: dict[str, Any],
        *,
        team_id: str | None = None,
        project_ids: list[str] | None = None,
    ) -> tuple[str | None, list[str] | None]:
        fresh_actor = self.store.actor_by_id(connection, actor["id"])
        live_roles = self.store._effective_project_roles(connection, fresh_actor)
        clean_team: str | None = None
        if team_id:
            if team_role(connection, team_id, fresh_actor["id"]) is None:
                raise KnowledgerAuthError(404, "not_found", message="Team not found or unauthorized.")
            clean_team = team_id
            team_projects = _team_project_ids(connection, team_id)
            live_roles = {pid: role for pid, role in live_roles.items() if pid in team_projects}
        clean_projects: list[str] | None = None
        if project_ids is not None:
            requested = list(dict.fromkeys(str(p).strip() for p in project_ids if str(p).strip()))
            if not requested:
                raise KnowledgerAuthError(422, "invalid_project_scope", message="project_ids cannot be empty when provided.")
            unauthorized = [pid for pid in requested if pid not in live_roles]
            if unauthorized:
                raise KnowledgerAuthError(
                    403,
                    "unauthorized_project_scope",
                    message="Cannot grant token access to unauthorized projects.",
                )
            clean_projects = requested
        return clean_team, clean_projects

    def issue_token(
        self,
        actor: dict[str, Any],
        *,
        scopes: list[str] | None = None,
        domains: list[str] | None = None,
        label: str = "",
        team_id: str | None = None,
        project_ids: list[str] | None = None,
        ttl_seconds: int = DEFAULT_TOKEN_TTL_SECONDS,
    ) -> dict[str, Any]:
        resolved_scopes = resolve_requested_scopes(scopes=scopes, domains=domains)
        ttl = max(300, min(int(ttl_seconds), MAX_TOKEN_TTL_SECONDS))
        now = self.clock()
        raw_token = TOKEN_PREFIX + token_urlsafe(32)
        digest = token_digest(raw_token)
        prefix = raw_token[:12]
        token_id = identifier()
        clean_label = str(label or "").strip()[:120]

        with self.store.database.connect(write=True) as conn:
            clean_team, clean_projects = self._validate_grant_scope(
                conn, actor, team_id=team_id, project_ids=project_ids,
            )
            conn.execute(
                """
                INSERT INTO knowledger_tokens (
                    id, token_digest, token_prefix, user_id, team_id, label,
                    scopes_json, project_ids_json, created_at, expires_at, revoked_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    token_id,
                    digest,
                    prefix,
                    actor["id"],
                    clean_team,
                    clean_label,
                    json.dumps(resolved_scopes, ensure_ascii=False),
                    json.dumps(clean_projects, ensure_ascii=False) if clean_projects is not None else None,
                    now,
                    now + ttl,
                ),
            )
        return {
            "token_id": token_id,
            "token_prefix": prefix,
            "access_token": raw_token,
            "token_type": "bearer",
            "label": clean_label,
            "scopes": resolved_scopes,
            "team_id": clean_team,
            "project_ids": clean_projects,
            "expires_at": now + ttl,
            "expires_in": ttl,
        }

    def start_device_flow(
        self,
        *,
        scopes: list[str] | None = None,
        domains: list[str] | None = None,
        label: str = "knowledger-cli",
        base_url: str = "",
        purpose: str = "knowledger_token",
    ) -> dict[str, Any]:
        if purpose == "web_session":
            resolved_scopes: list[str] = []
            if self.feishu_oauth is None:
                raise KnowledgerAuthError(
                    503,
                    "feishu_oauth_not_configured",
                    message="Feishu OAuth is not configured on this server (missing FEISHU_APP_ID / FEISHU_APP_SECRET).",
                )
        else:
            resolved_scopes = resolve_requested_scopes(scopes=scopes, domains=domains)
        now = self.clock()
        device_code = "kdev_" + token_urlsafe(24)
        digest = token_digest(device_code)
        clean_label = str(label or ("web-workbench" if purpose == "web_session" else "knowledger-cli")).strip()[:120]

        if self.feishu_oauth is not None:
            feishu_res = self.feishu_oauth.start_device_authorization()
            provider = "feishu"
            user_code = feishu_res["user_code"]
            feishu_device_code = feishu_res["device_code"]
            verify_url = feishu_res["verification_uri_complete"]
            expires_in = feishu_res["expires_in"]
            interval = feishu_res["interval"]
        else:
            provider = "local"
            feishu_device_code = None
            user_code = _generate_user_code()
            expires_in = DEVICE_CODE_TTL_SECONDS
            interval = 3
            root = base_url.rstrip("/")
            verify_url = (
                f"{root}/api/v1/knowledger/auth/verify?code={user_code}"
                if root
                else f"/api/v1/knowledger/auth/verify?code={user_code}"
            )
        expires_at = now + expires_in

        with self.store.database.connect(write=True) as conn:
            conn.execute(
                "UPDATE knowledger_device_codes SET status = 'expired', feishu_device_code = NULL WHERE status = 'pending' AND expires_at <= ?",
                (now,),
            )
            if provider == "local":
                for _ in range(8):
                    if conn.execute("SELECT 1 FROM knowledger_device_codes WHERE user_code = ?", (user_code,)).fetchone() is None:
                        break
                    user_code = _generate_user_code()
                root = base_url.rstrip("/")
                verify_url = (
                    f"{root}/api/v1/knowledger/auth/verify?code={user_code}"
                    if root
                    else f"/api/v1/knowledger/auth/verify?code={user_code}"
                )
            else:
                # Replace any stale historical record with the same Feishu user_code if reused.
                conn.execute(
                    "DELETE FROM knowledger_device_codes WHERE user_code = ? AND status IN ('expired', 'denied', 'consumed')",
                    (user_code,),
                )
            conn.execute(
                """
                INSERT INTO knowledger_device_codes (
                    device_code_digest, user_code, scopes_json, label, status,
                    approved_user_id, approved_team_id, approved_project_ids_json,
                    provider, feishu_device_code, purpose, verification_uri,
                    created_at, expires_at
                ) VALUES (?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    user_code,
                    json.dumps(resolved_scopes, ensure_ascii=False),
                    clean_label,
                    provider,
                    feishu_device_code,
                    purpose,
                    verify_url,
                    now,
                    expires_at,
                ),
            )
        return {
            "provider": provider,
            "device_code": device_code,
            "user_code": user_code,
            "verification_url": verify_url,
            "verification_uri_complete": verify_url,
            "scopes": resolved_scopes,
            "label": clean_label,
            "expires_in": expires_in,
            "interval": interval,
        }

    def get_device_info(self, user_code: str) -> dict[str, Any]:
        """Return safe public preview metadata for a device user_code (never exposes device_code)."""
        normalized = str(user_code or "").strip().upper()
        if not normalized:
            raise KnowledgerAuthError(422, "invalid_user_code", message="user_code is required.")
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT user_code, scopes_json, label, status, created_at, expires_at
                FROM knowledger_device_codes
                WHERE user_code = ?
                """,
                (normalized,),
            ).fetchone()
            if row is None:
                raise KnowledgerAuthError(404, "device_code_not_found", message="Unknown or expired user_code.")
            status = row["status"]
            if status in ("pending", "approved") and row["expires_at"] <= now:
                conn.execute(
                    "UPDATE knowledger_device_codes SET status = 'expired' WHERE user_code = ?",
                    (normalized,),
                )
                status = "expired"
        return {
            "user_code": row["user_code"],
            "label": row["label"],
            "scopes": json.loads(row["scopes_json"]),
            "status": status,
            "expires_in": max(0, int(row["expires_at"] - now)),
            "expired": status == "expired",
        }

    def approve_device_flow(
        self,
        actor: dict[str, Any],
        user_code: str,
        *,
        team_id: str | None = None,
        project_ids: list[str] | None = None,
        approve: bool = True,
    ) -> dict[str, Any]:
        normalized = str(user_code or "").strip().upper()
        if not normalized:
            raise KnowledgerAuthError(422, "invalid_user_code", message="user_code is required.")
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM knowledger_device_codes WHERE user_code = ?",
                (normalized,),
            ).fetchone()
            if row is None:
                raise KnowledgerAuthError(404, "device_code_not_found", message="Invalid or unknown user_code.")
            if row["status"] != "pending" or row["expires_at"] <= now:
                if row["status"] == "pending" and row["expires_at"] <= now:
                    conn.execute(
                        "UPDATE knowledger_device_codes SET status = 'expired' WHERE device_code_digest = ?",
                        (row["device_code_digest"],),
                    )
                raise KnowledgerAuthError(400, "device_code_expired", message="Device authorization request is no longer pending.")

            if not approve:
                conn.execute(
                    "UPDATE knowledger_device_codes SET status = 'denied', approved_user_id = ? WHERE device_code_digest = ?",
                    (actor["id"], row["device_code_digest"]),
                )
                return {"user_code": normalized, "status": "denied"}

            clean_team, clean_projects = self._validate_grant_scope(
                conn, actor, team_id=team_id, project_ids=project_ids,
            )
            conn.execute(
                """
                UPDATE knowledger_device_codes
                SET status = 'approved',
                    approved_user_id = ?,
                    approved_team_id = ?,
                    approved_project_ids_json = ?
                WHERE device_code_digest = ? AND status = 'pending'
                """,
                (
                    actor["id"],
                    clean_team,
                    json.dumps(clean_projects, ensure_ascii=False) if clean_projects is not None else None,
                    row["device_code_digest"],
                ),
            )
        return {
            "user_code": normalized,
            "status": "approved",
            "team_id": clean_team,
            "project_ids": clean_projects,
            "scopes": json.loads(row["scopes_json"]),
        }

    def exchange_device_code(
        self,
        device_code: str,
        *,
        expected_purpose: str = "knowledger_token",
    ) -> tuple[int, dict[str, Any]]:
        raw = str(device_code or "").strip()
        if not raw:
            raise KnowledgerAuthError(422, "invalid_device_code", message="device_code is required.")
        digest = token_digest(raw)
        now = self.clock()

        with self.store.database.connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM knowledger_device_codes WHERE device_code_digest = ?",
                (digest,),
            ).fetchone()
            if row is None:
                raise KnowledgerAuthError(400, "invalid_device_code", message="Unknown device_code.")
            row_purpose = row["purpose"] if "purpose" in row.keys() and row["purpose"] else "knowledger_token"
            if row_purpose != expected_purpose:
                raise KnowledgerAuthError(400, "invalid_device_code", message="Device code purpose mismatch.")
            if row["expires_at"] <= now and row["status"] in ("pending", "approved"):
                conn.execute(
                    "UPDATE knowledger_device_codes SET status = 'expired', feishu_device_code = NULL WHERE device_code_digest = ?",
                    (digest,),
                )
                raise KnowledgerAuthError(400, "expired_token", message="Device code expired. Re-run auth login.")

            row_provider = row["provider"] if "provider" in row.keys() and row["provider"] else "local"
            if row_provider == "feishu":
                if row["status"] == "denied":
                    raise KnowledgerAuthError(403, "access_denied", message="User denied the Feishu authorization request.")
                if row["status"] != "pending":
                    raise KnowledgerAuthError(400, "device_code_consumed", message="Device code has already been used or expired.")
                feishu_dev_code = row["feishu_device_code"]
                user_code = row["user_code"]
                scopes = json.loads(row["scopes_json"])
                label = row["label"]
            else:
                if row["status"] == "pending":
                    return 202, {"status": "authorization_pending", "user_code": row["user_code"]}
                if row["status"] == "denied":
                    raise KnowledgerAuthError(403, "access_denied", message="User denied the authorization request.")
                if row["status"] != "approved":
                    raise KnowledgerAuthError(400, "device_code_consumed", message="Device code has already been used or expired.")

                updated = conn.execute(
                    "UPDATE knowledger_device_codes SET status = 'consumed', feishu_device_code = NULL WHERE device_code_digest = ? AND status = 'approved'",
                    (digest,),
                ).rowcount
                if not updated:
                    raise KnowledgerAuthError(400, "device_code_consumed", message="Device code already consumed.")

                actor = self.store.actor_by_id(conn, row["approved_user_id"])
                scopes = json.loads(row["scopes_json"])
                approved_projects = json.loads(row["approved_project_ids_json"]) if row["approved_project_ids_json"] else None
                approved_team = row["approved_team_id"]
                label = row["label"]
                return self._finalize_knowledger_token(
                    conn, actor, scopes=scopes, approved_team=approved_team, approved_projects=approved_projects,
                    label=label, now=now,
                )

        # Feishu external network round-trips run strictly outside SQLite write locks.
        if self.feishu_oauth is None or not feishu_dev_code:
            raise KnowledgerAuthError(503, "feishu_oauth_not_configured", message="Feishu OAuth service is unavailable.")
        try:
            poll = self.feishu_oauth.poll_device_token(feishu_dev_code)
        except KnowledgerAuthError as err:
            if err.code in ("access_denied", "expired_token"):
                new_status = "denied" if err.code == "access_denied" else "expired"
                with self.store.database.connect(write=True) as conn:
                    conn.execute(
                        "UPDATE knowledger_device_codes SET status = ?, feishu_device_code = NULL WHERE device_code_digest = ? AND status = 'pending'",
                        (new_status, digest),
                    )
            raise
        if poll["status"] == "pending":
            return 202, {
                "status": "authorization_pending",
                "user_code": user_code,
                "slow_down": bool(poll.get("slow_down")),
            }

        uinfo = self.feishu_oauth.fetch_user_info(poll["access_token"])
        from .feishu_oauth import resolve_bound_feishu_user

        with self.store.database.connect(write=True) as conn:
            try:
                actor = resolve_bound_feishu_user(
                    conn,
                    self.store,
                    app_id=self.feishu_oauth.app_id,
                    open_id=uinfo["open_id"],
                    tenant_key=uinfo.get("tenant_key"),
                    expected_tenant_id=self.feishu_oauth.tenant_id,
                )
            except KnowledgerAuthError:
                conn.execute(
                    "UPDATE knowledger_device_codes SET status = 'denied', feishu_device_code = NULL WHERE device_code_digest = ? AND status = 'pending'",
                    (digest,),
                )
                raise
            updated = conn.execute(
                """
                UPDATE knowledger_device_codes
                SET status = 'consumed', approved_user_id = ?, feishu_device_code = NULL
                WHERE device_code_digest = ? AND status = 'pending'
                """,
                (actor["id"], digest),
            ).rowcount
            if not updated:
                raise KnowledgerAuthError(400, "device_code_consumed", message="Device code already consumed.")

            if expected_purpose == "web_session":
                session_token = token_urlsafe(32)
                conn.execute("DELETE FROM sessions WHERE user_id = ? AND expires_at <= ?", (actor["id"], now))
                conn.execute(
                    "INSERT INTO sessions VALUES (?, ?, ?)",
                    (token_digest(session_token), actor["id"], now + 12 * 3600),
                )
                return 200, {
                    "status": "approved",
                    "access_token": session_token,
                    "token_type": "bearer",
                    "user": {
                        "id": actor["id"],
                        "email": actor["email"],
                        "open_id": uinfo["open_id"],
                        "name": uinfo.get("name") or "",
                    },
                }
            return self._finalize_knowledger_token(
                conn,
                actor,
                scopes=scopes,
                approved_team=None,
                approved_projects=None,
                label=label,
                now=now,
                extra_user={"open_id": uinfo["open_id"], "name": uinfo.get("name") or ""},
            )

    def _finalize_knowledger_token(
        self,
        conn,
        actor: dict[str, Any],
        *,
        scopes: list[str],
        approved_team: str | None,
        approved_projects: list[str] | None,
        label: str,
        now: float,
        extra_user: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        raw_token = TOKEN_PREFIX + token_urlsafe(32)
        t_digest = token_digest(raw_token)
        t_prefix = raw_token[:12]
        token_id = identifier()
        expires_at = now + DEFAULT_TOKEN_TTL_SECONDS
        conn.execute(
            """
            INSERT INTO knowledger_tokens (
                id, token_digest, token_prefix, user_id, team_id, label,
                scopes_json, project_ids_json, created_at, expires_at, revoked_at, last_used_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                token_id,
                t_digest,
                t_prefix,
                actor["id"],
                approved_team,
                label,
                json.dumps(scopes, ensure_ascii=False),
                json.dumps(approved_projects, ensure_ascii=False) if approved_projects is not None else None,
                now,
                expires_at,
            ),
        )
        user_payload = {"id": actor["id"], "email": actor["email"], **(extra_user or {})}
        return 200, {
            "status": "approved",
            "token_id": token_id,
            "token_prefix": t_prefix,
            "access_token": raw_token,
            "token_type": "bearer",
            "scopes": scopes,
            "team_id": approved_team,
            "project_ids": approved_projects,
            "user": user_payload,
            "expires_at": expires_at,
            "expires_in": DEFAULT_TOKEN_TTL_SECONDS,
        }

    def authenticate_bearer(self, raw_token: str) -> AuthContext:
        token = str(raw_token or "").strip()
        if not token:
            raise KnowledgerAuthError(401, "authentication_required", message="Bearer token is required.")
        if token.startswith(TOKEN_PREFIX):
            now = self.clock()
            digest = token_digest(token)
            with self.store.database.connect(write=True) as conn:
                row = conn.execute(
                    """
                    SELECT t.*, u.email, u.is_admin
                    FROM knowledger_tokens AS t
                    JOIN users AS u ON u.id = t.user_id
                    WHERE t.token_digest = ? AND t.revoked_at IS NULL AND t.expires_at > ?
                    """,
                    (digest, now),
                ).fetchone()
                if row is None:
                    raise KnowledgerAuthError(
                        401,
                        "invalid_token",
                        message="Knowledger token is invalid, expired, or revoked.",
                        hint="knowledger auth login --domain all --no-wait --json",
                    )
                conn.execute(
                    "UPDATE knowledger_tokens SET last_used_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
            actor = {"id": row["user_id"], "email": row["email"], "is_admin": bool(row["is_admin"])}
            scopes = frozenset(json.loads(row["scopes_json"]))
            raw_projects = json.loads(row["project_ids_json"]) if row["project_ids_json"] else None
            allowed_projects = frozenset(raw_projects) if raw_projects is not None else None
            return AuthContext(
                actor=actor,
                token_id=row["id"],
                scopes=scopes,
                allowed_projects=allowed_projects,
                team_id=row["team_id"],
                is_scoped_token=True,
                token_prefix=row["token_prefix"],
                label=row["label"],
                expires_at=row["expires_at"],
            )

        # Fallback to standard web session authentication (full backward compatibility).
        actor = self.store.authenticate(token)
        return AuthContext(
            actor=actor,
            token_id=None,
            scopes=VALID_SCOPES,
            allowed_projects=None,
            team_id=None,
            is_scoped_token=False,
            label="web-session",
        )

    @staticmethod
    def require_scope(auth_ctx: AuthContext, required_scope: str) -> None:
        if required_scope not in auth_ctx.scopes:
            raise KnowledgerAuthError(
                403,
                "missing_scope",
                message=f"Token is missing required scope '{required_scope}'.",
                missing_scopes=[required_scope],
                hint=f"knowledger auth login --scope {required_scope} --no-wait --json",
            )

    def effective_roles(
        self,
        connection,
        auth_ctx: AuthContext,
        *,
        team_id: str | None = None,
        requested_project_ids: list[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Recompute LIVE user ACL intersected with token team/project ceiling."""
        fresh_actor = self.store.actor_by_id(connection, auth_ctx.actor["id"])
        roles = self.store._effective_project_roles(connection, fresh_actor)

        bound_team = auth_ctx.team_id
        if bound_team:
            if team_id and team_id != bound_team:
                raise KnowledgerAuthError(404, "not_found", message="Requested team outside token scope.")
            if team_role(connection, bound_team, fresh_actor["id"]) is None:
                return fresh_actor, {}
            team_projects = _team_project_ids(connection, bound_team)
            roles = {pid: role for pid, role in roles.items() if pid in team_projects}
        elif team_id:
            if team_role(connection, team_id, fresh_actor["id"]) is None:
                raise KnowledgerAuthError(404, "not_found", message="Team not found or unauthorized.")
            team_projects = _team_project_ids(connection, team_id)
            roles = {pid: role for pid, role in roles.items() if pid in team_projects}

        if auth_ctx.allowed_projects is not None:
            roles = {pid: role for pid, role in roles.items() if pid in auth_ctx.allowed_projects}

        if requested_project_ids is not None:
            requested = list(dict.fromkeys(str(p).strip() for p in requested_project_ids if str(p).strip()))
            if not requested:
                return fresh_actor, roles
            for pid in requested:
                if pid not in roles:
                    raise KnowledgerAuthError(404, "not_found", message="Requested project not found or unauthorized.")
            roles = {pid: roles[pid] for pid in requested}
        return fresh_actor, roles

    def status(self, auth_ctx: AuthContext) -> dict[str, Any]:
        with self.store.database.connect() as conn:
            fresh_actor, roles = self.effective_roles(conn, auth_ctx)
        return {
            "verified": True,
            "identity": "user",
            "auth_mode": "scoped_token" if auth_ctx.is_scoped_token else "session",
            "token_id": auth_ctx.token_id,
            "token_prefix": auth_ctx.token_prefix,
            "label": auth_ctx.label,
            "user": {"id": fresh_actor["id"], "email": fresh_actor["email"]},
            "scopes": sorted(auth_ctx.scopes),
            "team_id": auth_ctx.team_id,
            "token_project_ids": sorted(auth_ctx.allowed_projects) if auth_ctx.allowed_projects is not None else None,
            "effective_project_ids": sorted(roles.keys()),
            "effective_roles": roles,
            "expires_at": auth_ctx.expires_at,
        }

    def list_tokens(self, actor: dict[str, Any]) -> list[dict[str, Any]]:
        now = self.clock()
        with self.store.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, token_prefix, team_id, label, scopes_json, project_ids_json,
                       created_at, expires_at, revoked_at, last_used_at
                FROM knowledger_tokens
                WHERE user_id = ?
                ORDER BY created_at DESC
                """,
                (actor["id"],),
            ).fetchall()
        return [
            {
                "token_id": r["id"],
                "token_prefix": r["token_prefix"],
                "team_id": r["team_id"],
                "label": r["label"],
                "scopes": json.loads(r["scopes_json"]),
                "project_ids": json.loads(r["project_ids_json"]) if r["project_ids_json"] else None,
                "active": r["revoked_at"] is None and r["expires_at"] > now,
                "created_at": r["created_at"],
                "expires_at": r["expires_at"],
                "revoked_at": r["revoked_at"],
                "last_used_at": r["last_used_at"],
            }
            for r in rows
        ]

    def revoke_token(self, actor: dict[str, Any], *, token_id: str | None = None, raw_token: str | None = None) -> bool:
        now = self.clock()
        with self.store.database.connect(write=True) as conn:
            if token_id:
                changed = conn.execute(
                    "UPDATE knowledger_tokens SET revoked_at = ? WHERE id = ? AND user_id = ? AND revoked_at IS NULL",
                    (now, token_id, actor["id"]),
                ).rowcount
                return bool(changed)
            if raw_token and raw_token.startswith(TOKEN_PREFIX):
                changed = conn.execute(
                    "UPDATE knowledger_tokens SET revoked_at = ? WHERE token_digest = ? AND user_id = ? AND revoked_at IS NULL",
                    (now, token_digest(raw_token), actor["id"]),
                ).rowcount
                return bool(changed)
        if raw_token:
            self.store.logout(raw_token)
            return True
        return False

    def record_audit(
        self,
        auth_ctx: AuthContext,
        *,
        channel: str,
        tool_name: str,
        scope_required: str,
        team_id: str | None = None,
        project_ids: list[str] | None = None,
        ok: bool = True,
        error_code: str | None = None,
        summary: dict[str, Any] | None = None,
    ) -> str:
        log_id = identifier()
        with self.store.database.connect(write=True) as conn:
            conn.execute(
                """
                INSERT INTO knowledger_audit_logs (
                    id, actor_id, token_id, channel, tool_name, scope_required,
                    team_id, project_ids_json, ok, error_code, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    auth_ctx.actor["id"],
                    auth_ctx.token_id,
                    channel,
                    tool_name,
                    scope_required,
                    team_id or auth_ctx.team_id,
                    json.dumps(sorted(set(project_ids or [])), ensure_ascii=False),
                    1 if ok else 0,
                    error_code,
                    json.dumps(summary or {}, ensure_ascii=False),
                    self.clock(),
                ),
            )
        return log_id

    def list_audit_logs(self, actor: dict[str, Any], *, limit: int = 50) -> list[dict[str, Any]]:
        cap = max(1, min(int(limit), 200))
        with self.store.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, token_id, channel, tool_name, scope_required, team_id,
                       project_ids_json, ok, error_code, summary_json, created_at
                FROM knowledger_audit_logs
                WHERE actor_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (actor["id"], cap),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "token_id": r["token_id"],
                "channel": r["channel"],
                "tool_name": r["tool_name"],
                "scope_required": r["scope_required"],
                "team_id": r["team_id"],
                "project_ids": json.loads(r["project_ids_json"]),
                "ok": bool(r["ok"]),
                "error_code": r["error_code"],
                "summary": json.loads(r["summary_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
