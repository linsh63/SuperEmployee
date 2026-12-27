"""Thread-safe cancellation propagation and per-session active run tracking."""

from __future__ import annotations

from contextlib import contextmanager
import logging
from threading import Event, Lock
from typing import Callable


logger = logging.getLogger(__name__)


class TurnCancelledError(Exception):
    """Raised when an active Agent turn is cancelled by the user or client disconnect."""

    def __init__(self, reason: str = "cancelled"):
        super().__init__(reason)
        self.reason = reason


class CancellationToken:
    """Cooperative + interrupt-hook cancellation token supporting parent-to-child propagation."""

    def __init__(self) -> None:
        self._event = Event()
        self._lock = Lock()
        self._reason: str | None = None
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._next_id = 0

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise TurnCancelledError(self.reason or "cancelled")

    def cancel(self, reason: str = "cancelled") -> bool:
        """Mark cancelled once and run all registered interrupt hooks outside the lock."""
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason or "cancelled"
            self._event.set()
            callbacks = list(self._callbacks.values())
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.debug("cancellation callback ignored error", exc_info=True)
        return True

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register an interrupt callback; invokes immediately if already cancelled."""
        run_now = False
        token_id = -1
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                token_id = self._next_id
                self._next_id += 1
                self._callbacks[token_id] = callback
        if run_now:
            try:
                callback()
            except Exception:
                logger.debug("immediate cancellation callback ignored error", exc_info=True)
            return lambda: None

        def unregister() -> None:
            with self._lock:
                self._callbacks.pop(token_id, None)

        return unregister

    @contextmanager
    def register(self, callback: Callable[[], None]):
        """Context manager that attaches a cleanup/interrupt hook for the wrapped block."""
        unregister = self.on_cancel(callback)
        try:
            yield
        finally:
            unregister()

    def wait(self, timeout: float) -> bool:
        """Wait up to timeout seconds; returns True immediately if cancelled."""
        return self._event.wait(max(0.0, float(timeout)))

    def sleep(self, seconds: float) -> None:
        """Cancellable sleep that raises TurnCancelledError immediately upon cancellation."""
        if self.wait(seconds):
            raise TurnCancelledError(self.reason or "cancelled")

    def child(self) -> tuple[CancellationToken, Callable[[], None]]:
        """Create a child token cancelled whenever this parent is cancelled.

        Cancelling the child never cancels the parent. Call the returned detach function
        when the child scope exits so finished sub-tasks are not retained by the parent.
        """
        child_token = CancellationToken()

        def _propagate() -> None:
            child_token.cancel(self.reason or "parent_cancelled")

        detach = self.on_cancel(_propagate)
        return child_token, detach

    @contextmanager
    def child_scope(self):
        """Context manager yielding a linked child token and auto-detaching on exit."""
        child_token, detach = self.child()
        try:
            yield child_token
        finally:
            detach()


class ActiveRunRegistry:
    """In-memory map of active chat runs keyed by (actor_id, session_id) for explicit cancel APIs."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._runs: dict[tuple[str, str], tuple[str, CancellationToken]] = {}

    def register(self, actor_id: str, session_id: str, request_id: str, token: CancellationToken) -> None:
        with self._lock:
            self._runs[(actor_id, session_id)] = (request_id, token)

    def unregister(self, actor_id: str, session_id: str, request_id: str) -> None:
        with self._lock:
            current = self._runs.get((actor_id, session_id))
            if current is not None and current[0] == request_id:
                self._runs.pop((actor_id, session_id), None)

    def cancel(
        self,
        actor_id: str,
        session_id: str,
        *,
        request_id: str | None = None,
        reason: str = "user_stopped",
    ) -> bool:
        """Cancel the caller's active turn on this session (scoped strictly to actor_id)."""
        with self._lock:
            entry = self._runs.get((actor_id, session_id))
            if entry is None:
                return False
            active_request_id, token = entry
            if request_id is not None and active_request_id != request_id:
                return False
        return token.cancel(reason)

    def is_active(self, actor_id: str, session_id: str) -> bool:
        with self._lock:
            entry = self._runs.get((actor_id, session_id))
            return entry is not None and not entry[1].is_cancelled()
