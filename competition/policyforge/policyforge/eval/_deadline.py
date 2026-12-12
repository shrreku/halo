"""Elapsed-time limits for synchronous CLI and main-thread chat requests."""

import signal
import time
from contextlib import contextmanager


@contextmanager
def deadline(seconds: float, exception: Exception):
    started = time.monotonic()
    remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    if 0 < remaining <= seconds:
        yield
        return

    def expire(signum, frame):
        raise exception

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if remaining:
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining - (time.monotonic() - started)))
