"""评测超时工具。

- ``time_limit`` / ``EvalTimeout``: 基于 SIGALRM, 用于主线程内轻量逻辑 (数学评测等)。
- ``run_with_process_timeout``: 在子进程中执行, 超时 terminate/kill, 用于 HumanEval/MBPP 等 ``exec`` 场景。
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import sys
from contextlib import contextmanager
from typing import Any, Callable, Optional, Tuple

DEFAULT_CODE_EVAL_TIMEOUT = 10.0


class EvalTimeout(Exception):
    """单条数据评测超时。"""


@contextmanager
def time_limit(seconds: float):
    """with 块内超过 seconds 秒则抛 EvalTimeout; seconds<=0 表示不限制。"""
    if not seconds or seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise EvalTimeout(f"evaluation exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _mp_context() -> mp.context.BaseContext:
    if sys.platform != "win32" and "fork" in mp.get_all_start_methods():
        return mp.get_context("fork")
    return mp.get_context("spawn")


def _process_target(
    queue: mp.Queue,
    target: Callable[..., Any],
    args: tuple,
    kwargs: dict,
) -> None:
    try:
        queue.put(("ok", target(*args, **kwargs)))
    except BaseException as exc:
        queue.put(("err", repr(exc)))


def run_with_process_timeout(
    target: Callable[..., Any],
    args: tuple = (),
    kwargs: Optional[dict] = None,
    timeout: float = DEFAULT_CODE_EVAL_TIMEOUT,
) -> Tuple[bool, Optional[Any], Optional[str]]:
    """在子进程中运行 target, 超时则终止子进程。

    Returns:
        (completed, result, error_message)
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    kwargs = kwargs or {}
    ctx = _mp_context()
    queue: mp.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_process_target,
        args=(queue, target, args, kwargs),
        daemon=True,
    )
    proc.start()
    proc.join(timeout)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        return False, None, f"execution timed out after {timeout:g}s"

    if queue.empty():
        code = proc.exitcode
        if code not in (0, None):
            return False, None, f"worker exited with code {code}"
        return False, None, "worker produced no result"

    status, payload = queue.get()
    if status == "ok":
        return True, payload, None
    return False, None, str(payload)
