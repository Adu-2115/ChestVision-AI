"""
Save this as: backend/app/concurrency.py

Shared concurrency primitives for bounding blocking work that FastAPI
route handlers hand off to threadpools.
"""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor


class ConcurrencyGate:
    """
    Non-blocking admission gate: try_acquire() returns False immediately
    once `limit` is reached, rather than queueing the caller (unlike
    asyncio.Semaphore, whose acquire() blocks/queues). This lets callers
    reject with 429 before any work is submitted, instead of making the
    caller wait for a slot.
    """
    def __init__(self, limit: int):
        self.limit = limit
        self._count = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        async with self._lock:
            if self._count >= self.limit:
                return False
            self._count += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            self._count = max(0, self._count - 1)


INFERENCE_CONCURRENCY_LIMIT = int(os.getenv('INFERENCE_CONCURRENCY_LIMIT', '2'))
IO_EXECUTOR_MAX_WORKERS = int(os.getenv('IO_EXECUTOR_MAX_WORKERS', '6'))
INFERENCE_RETRY_AFTER_SECONDS = int(os.getenv('INFERENCE_RETRY_AFTER_SECONDS', '10'))

# Reserved exclusively for model_service.run_inference(...) — sized equal
# to the gate's limit so nothing silently queues inside the executor once
# the gate has already said yes. If --workers N is ever added to the
# Dockerfile's uvicorn command, each worker process gets its own gate and
# executors here, so the real cap becomes "N × limit", not a true global
# cap — not a problem introduced by this module, but worth knowing before
# tuning the limit after such a deployment change.
inference_executor = ThreadPoolExecutor(
    max_workers=INFERENCE_CONCURRENCY_LIMIT, thread_name_prefix="inference"
)

# For every other blocking call: file I/O, PIL decode, the CLIP OOD
# forward pass, psycopg2 calls, PNG encoding, os.remove, PDF building.
# Deliberately NOT gated by inference_gate — gating cheap/fast operations
# with the same small limit would reject valid requests with 429 purely
# because the (much heavier) ensemble inference happens to be busy.
general_executor = ThreadPoolExecutor(
    max_workers=IO_EXECUTOR_MAX_WORKERS, thread_name_prefix="io"
)

inference_gate = ConcurrencyGate(limit=INFERENCE_CONCURRENCY_LIMIT)
