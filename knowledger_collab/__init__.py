"""Decoupled local multi-agent collaboration host consuming Knowledger strictly over MCP or A2A.

Zero imports from `harness.*`: Knowledger participates purely as an external standard member.
"""

from .channel import ChannelAdapter, GroupBroadcastEvent, LocalConsoleAdapter, MemoryChannelAdapter
from .html_deck import render_html_deck
from .knowledger_client import KnowledgerClientError, KnowledgerMemberClient, load_saved_credentials
from .llm_client import OpenAICompatLLMClient, configured_collab_llm
from .ppt_workflow import CollabPPTResult, run_ppt_collab_workflow
from .verifier import VerificationReport, verify_ppt_deck

__all__ = [
    "ChannelAdapter",
    "CollabPPTResult",
    "GroupBroadcastEvent",
    "KnowledgerClientError",
    "KnowledgerMemberClient",
    "LocalConsoleAdapter",
    "MemoryChannelAdapter",
    "OpenAICompatLLMClient",
    "VerificationReport",
    "configured_collab_llm",
    "load_saved_credentials",
    "render_html_deck",
    "run_ppt_collab_workflow",
    "verify_ppt_deck",
]
