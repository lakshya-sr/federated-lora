"""Optional event stream shared by local Flower simulation processes."""

import json
import os
from collections.abc import Callable
from time import time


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
