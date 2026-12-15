"""Keep the unmodified SDK's aiohttp session on one owned thread/event loop."""

import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from threading import BoundedSemaphore, RLock


class ThreadBoundHindsight:
    """Synchronous host facade for API threads, worker processes and async shutdown.

    The pinned SDK's sync methods use the calling thread's event loop while its
    HTTP session retains the first loop. Dispatching every call, including close,
    on the same thread preserves its original implementation and connection pool.
    """

    METHODS=frozenset({'create_bank','retain','retain_batch','recall','delete_bank','get_version'})

    def __init__(self,factory,*,wait_timeout,max_pending=8):
        self._factory=factory
        self._wait_timeout=wait_timeout
        self._pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='project-memory-sdk')
        self._slots=BoundedSemaphore(max_pending)
        self._lock=RLock()
        self._closed=False
        self._pending=set()
        self._client=self._loop=None

    def _run(self,method,args,kwargs):
        if self._loop is None:
            self._loop=asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._client=self._factory()
        return getattr(self._client,method)(*args,**kwargs)

    def _finished(self,future):
        with self._lock:
            self._pending.discard(future)
        self._slots.release()

    def __getattr__(self,method):
        if method not in self.METHODS:
            raise AttributeError(method)
        def invoke(*args,**kwargs):
            if not self._slots.acquire(blocking=False):
                raise RuntimeError('memory_client_busy')
            with self._lock:
                if self._closed:
                    self._slots.release()
                    raise RuntimeError('memory_client_closed')
                future=self._pool.submit(self._run,method,args,kwargs)
                self._pending.add(future)
                future.add_done_callback(self._finished)
            try:
                return future.result(timeout=self._wait_timeout)
            except FutureTimeout:
                # Cancel queued calls. An already running native request remains bounded by its
                # SDK timeout; a write is not claimed cancelled or exactly-once.
                future.cancel()
                raise TimeoutError('memory_client_deadline') from None
        return invoke

    def _close(self):
        try:
            if self._client is not None:
                self._client.close()
        finally:
            if self._loop is not None:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                self._loop.close()
                asyncio.set_event_loop(None)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed=True
            for future in tuple(self._pending):
                future.cancel()
            closing=self._pool.submit(self._close)
        try:
            closing.result(timeout=self._wait_timeout+1)
        finally:
            # If an in-flight native request outlives this wait, the queued close still runs
            # afterwards. Do not cancel it and leave its session permanently unclosed.
            self._pool.shutdown(wait=False)
