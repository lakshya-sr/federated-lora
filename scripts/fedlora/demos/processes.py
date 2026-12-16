"""Manage child processes launched by local demos and the training console."""

import json
import os
import signal
import subprocess
from pathlib import Path
from time import monotonic, sleep


def listening_port(events: Path, server: subprocess.Popen, timeout: float = 30) -> int:
    deadline = monotonic() + timeout
    offset = 0
    while monotonic() < deadline:
        if events.exists():
            with events.open(encoding="utf-8") as stream:
                stream.seek(offset)
                while (line := stream.readline()).endswith("\n"):
                    offset = stream.tell()
                    event = json.loads(line)
                    if event.get("event") == "listening":
                        return event["port"]
        if server.poll() is not None:
            raise RuntimeError(f"training server exited with status {server.returncode} before it opened a port")
        sleep(0.05)
    raise RuntimeError("training server did not open a port before the startup deadline")


def terminate(process: subprocess.Popen | None, timeout: float = 4) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()
