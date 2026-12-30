"""Minimal read-only A2A (Agent-to-Agent) gateway for Knowledger."""

from .api import a2a_card_routes, a2a_routes
from .server import KnowledgerA2AServer

__all__ = ["KnowledgerA2AServer", "a2a_card_routes", "a2a_routes"]
