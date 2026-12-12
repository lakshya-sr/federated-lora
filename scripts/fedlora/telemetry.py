"""Optional event stream shared by local Flower simulation processes."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter, time


EventSink = Callable[[dict], None]


def file_sink(path: str) -> EventSink | None:
    if not path:
        return None

    def publish(event: dict) -> None:
        line = json.dumps({"at": time(), **event}, allow_nan=False).encode() + b"\n"
        # A single append keeps records intact when several Flower workers write.
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

    return publish


@contextmanager
def startup_stage(role: str, stage: str) -> Iterator[None]:
    """Append timings and process memory when running a startup profile on Linux."""
    emit = file_sink(os.environ.get("FEDLORA_STARTUP_PROFILE", ""))
    if emit is None:
        yield
        return

    import resource

    start = perf_counter()
    yield
    emit({
        "event": "startup-stage", "role": role, "stage": stage, "pid": os.getpid(),
        "elapsed_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    })
