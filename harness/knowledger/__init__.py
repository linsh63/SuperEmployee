"""Knowledger: Open trustworthy knowledge service, scoped auth, MCP tools, and CLI backend."""

from __future__ import annotations

__all__ = [
    "AuthContext",
    "DOMAIN_SCOPES",
    "KnowledgerAuthError",
    "KnowledgerAuthService",
    "KnowledgerService",
    "TOKEN_PREFIX",
    "VALID_SCOPES",
]


def __getattr__(name: str):
    if name in ("AuthContext", "DOMAIN_SCOPES", "KnowledgerAuthError", "KnowledgerAuthService", "TOKEN_PREFIX", "VALID_SCOPES"):
        from . import auth
        return getattr(auth, name)
    if name == "KnowledgerService":
        from .service import KnowledgerService
        return KnowledgerService
    raise AttributeError(name)
