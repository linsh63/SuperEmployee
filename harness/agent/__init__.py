"""Bounded Tool-Calling Agent Runtime, cancellation propagation, and progressive skills."""

from __future__ import annotations

from .cancellation import ActiveRunRegistry, CancellationToken, TurnCancelledError

_LAZY_EXPORTS = {
    "ToolExecutionRecord": ".executor",
    "ToolExecutor": ".executor",
    "canonical_args_signature": ".executor",
    "AgentLoopConfig": ".loop",
    "AgentLoopResult": ".loop",
    "BoundedAgentLoop": ".loop",
    "agent_loop_enabled": ".loop",
    "agent_write_tools_enabled": ".loop",
    "ToolContext": ".tools",
    "ToolRegistry": ".tools",
    "ToolResult": ".tools",
    "ToolRuntimeConfig": ".tools",
    "ToolSpec": ".tools",
    "build_default_tool_registry": ".tools",
    "SkillDocument": ".skills",
    "SkillMetadata": ".skills",
    "SkillRegistry": ".skills",
    "agent_skills_enabled": ".skills",
    "build_default_skill_registry": ".skills",
}

__all__ = [
    "ActiveRunRegistry",
    "CancellationToken",
    "TurnCancelledError",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module = import_module(module_name, __name__)
    return getattr(module, name)
