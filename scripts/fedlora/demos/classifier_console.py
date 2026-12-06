"""Expose classifier demos through the shared dashboard run manager."""

import os
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING
from collections.abc import Callable
from pathlib import Path

from .processes import terminate

if TYPE_CHECKING:
    from ..dashboard import Run, RunManager


@dataclass(frozen=True)
class ClassifierConsole:
    name: str
    module: str
    base: str
    adapter: str
    results: str
    options: Callable[[], dict]
    validate: Callable[[dict], dict]
    predict: Callable[[Path, str], dict]

    def _describe(self, run: "Run") -> dict:
        return {
            "checkpoint": (run.directory / self.adapter).is_file(),
            "base_ready": self._prepared(run),
        }

    def _prepared(self, run: "Run") -> bool:
        return (run.directory / self.base).is_file() and any(event["event"] == "prepared" for event in run.events)

    def get(self, handler, manager: "RunManager", url) -> bool:
        prefix = f"/api/{self.name}/"
        if url.path == prefix + "options":
            handler.send_json(self.options())
        elif url.path == prefix + "run":
            handler.send_snapshot(url.query, workload=self.name, describe=self._describe)
        elif url.path == prefix + "export":
            run = manager.last_run(self.name)
            if run and run.status == "completed" and (run.directory / self.results).is_file():
                handler.send_data(
                    (run.directory / self.results).read_bytes(), "application/json",
                    filename=f"{run.id}-{self.name}.json",
                )
            else:
                handler.send_json({"error": "Finish this demo to export its results."}, HTTPStatus.NOT_FOUND)
        else:
            return False
        return True

    def post(self, handler, manager: "RunManager", path: str, payload) -> bool:
        prefix = f"/api/{self.name}/"
        if path == prefix + "predict":
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
                raise ValueError("Enter text between 1 and 1,000 characters.")
            run = manager.last_run(self.name)
            if run is None or not self._prepared(run):
                raise RuntimeError("Start this demo to prepare a classifier.")
            with handler.generation:
                handler.send_json(self.predict(run.directory, text.strip()))
            return True
        if path == prefix + "run":
            manager.start_workload(
                self.name, self.validate(payload),
                partial(_execute, manager, module=self.module, results=self.results),
                output=manager.output / self.name,
            )
        elif path == prefix + "stop":
            manager.cancel(self.name)
        else:
            return False
        handler.send_json({"ok": True}, HTTPStatus.ACCEPTED)
        return True


def _execute(manager: "RunManager", run: "Run", module: str, results: str) -> None:
    process = None
    error = None
    events_path = run.directory / "events.jsonl"
    logs_path = run.directory / f"{run.workload}.log"
    cmd = [sys.executable, "-m", module, "--output", str(run.directory)]
    for key, value in run.settings.items():
        cmd.extend((f"--{key}", str(value)))
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    try:
        with logs_path.open("wb") as output:
            process = subprocess.Popen(
                cmd, cwd=manager.app.parent, stdout=output, stderr=subprocess.STDOUT,
                env=env, start_new_session=True,
            )
        while not events_path.exists() and process.poll() is None and not run.stop.wait(0.05):
            pass
        if events_path.exists():
            with events_path.open(encoding="utf-8") as events, logs_path.open(encoding="utf-8", errors="replace") as logs:
                while process.poll() is None and not run.stop.wait(0.1):
                    manager.drain(run, events, logs, started_event="listening")
                manager.drain(run, events, logs, started_event="listening")
        else:
            with manager.lock:
                run.logs.extend(logs_path.read_text(errors="replace").splitlines())
        if not run.stop.is_set() and (process.returncode or not (run.directory / results).is_file()):
            raise RuntimeError("The demo exited early. See its run log.")
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)
    finally:
        try:
            terminate(process)
        except ProcessLookupError:
            pass
        manager.finish(run, error)
