"""
Tests for ConcurrencyGate in app/concurrency.py.

Save this as: backend/tests/test_concurrency_gate.py

pytest-asyncio is not a dependency of this repo (see requirements-dev.txt),
so async behaviour is exercised via plain test functions that call
asyncio.run(...) on an inner async function, rather than using an
async def test_* function with a pytest plugin.
"""
import asyncio

from app.concurrency import (
    ConcurrencyGate,
    INFERENCE_CONCURRENCY_LIMIT,
    IO_EXECUTOR_MAX_WORKERS,
    INFERENCE_RETRY_AFTER_SECONDS,
)


def test_gate_allows_up_to_limit_concurrent_acquires():
    async def _run():
        gate = ConcurrencyGate(limit=2)
        first = await gate.try_acquire()
        second = await gate.try_acquire()
        return first, second

    first, second = asyncio.run(_run())
    assert first is True
    assert second is True


def test_gate_blocks_once_limit_reached():
    async def _run():
        gate = ConcurrencyGate(limit=2)
        await gate.try_acquire()
        await gate.try_acquire()
        return await gate.try_acquire()

    third = asyncio.run(_run())
    assert third is False


def test_gate_release_frees_a_slot():
    async def _run():
        gate = ConcurrencyGate(limit=2)
        await gate.try_acquire()
        await gate.try_acquire()
        blocked = await gate.try_acquire()
        await gate.release()
        after_release = await gate.try_acquire()
        return blocked, after_release

    blocked, after_release = asyncio.run(_run())
    assert blocked is False
    assert after_release is True


def test_gate_is_atomic_under_concurrent_tasks():
    async def _run():
        gate = ConcurrencyGate(limit=5)
        results = await asyncio.gather(*[gate.try_acquire() for _ in range(50)])
        return results

    results = asyncio.run(_run())
    assert results.count(True) == 5
    assert results.count(False) == 45


def test_default_env_vars_have_expected_values():
    assert INFERENCE_CONCURRENCY_LIMIT == 2
    assert IO_EXECUTOR_MAX_WORKERS == 6
    assert INFERENCE_RETRY_AFTER_SECONDS == 10
