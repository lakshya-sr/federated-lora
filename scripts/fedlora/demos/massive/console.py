"""Mount the MASSIVE training view and its API in the dashboard."""

import os
import subprocess
import sys
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING

from ..processes import terminate
from .runtime import ADAPTER, BASE, CACHE, DEFAULTS, EVENTS, RESULTS, compare_predictions, validate

if TYPE_CHECKING:
    from ...dashboard import Run, RunManager

UI = Path(__file__).with_name("ui")
PREFIX = "/api/massive/"


def add_assets(assets: dict) -> None:
    markup, content_type = assets["/"]
    markup = markup.replace(
        b"<!-- DEMO_ASSETS -->",
        b'<link rel="stylesheet" href="/massive.css">\n  <script src="/massive.js" defer></script>',
    )
    markup = markup.replace(b"<!-- DEMO_NAV -->", (UI / "navigation.html").read_bytes().strip())
    markup = markup.replace(b"<!-- DEMO_PANEL -->", (UI / "panel.html").read_bytes())
    assets["/"] = (markup, content_type)
    assets["/massive.js"] = ((UI / "massive.js").read_bytes(), "text/javascript; charset=utf-8")
    assets["/massive.css"] = ((UI / "massive.css").read_bytes(), "text/css; charset=utf-8")


def options() -> dict:
    return {
        "defaults": DEFAULTS,
        "parameters": 4_377_148,
        "examples": [
            {"label": "Alarm", "text": "Wake me up tomorrow at seven in the morning."},
            {"label": "Weather", "text": "Will it rain this weekend in Mumbai?"},
            {"label": "Music", "text": "Play something by Miles Davis."},
            {"label": "Calendar", "text": "Move my dentist appointment to Friday afternoon."},
        ],
    }


def _prepared(run: "Run") -> bool:
    return (run.directory / BASE).is_file() and any(event["event"] == "prepared" for event in run.events)


def _describe(run: "Run") -> dict:
    return {"checkpoint": (run.directory / ADAPTER).is_file(), "base_ready": _prepared(run)}


def get(handler, manager: "RunManager", url) -> bool:
    if url.path == PREFIX + "options":
        handler.send_json(options())
    elif url.path == PREFIX + "run":
        handler.send_snapshot(url.query, workload="massive", describe=_describe)
    elif url.path == PREFIX + "export":
        run = manager.last_run("massive")
        if run and run.status == "completed" and (run.directory / RESULTS).is_file():
            handler.send_data(
                (run.directory / RESULTS).read_bytes(), "application/json", filename=f"{run.id}-massive.json",
            )
        else:
            handler.send_json({"error": "Finish the MASSIVE run to export its results."}, HTTPStatus.NOT_FOUND)
    else:
        return False
    return True


def post(handler, manager: "RunManager", path: str, payload) -> bool:
    if path == PREFIX + "predict":
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
            raise ValueError("Enter text between 1 and 1,000 characters.")
        run = manager.last_run("massive")
        if run is None or not _prepared(run):
            raise RuntimeError("Start a MASSIVE run to prepare the classifier.")
        with handler.generation:
            handler.send_json(compare_predictions(run.directory, text.strip(), manager.app.parent / CACHE))
        return True
    if path == PREFIX + "run":
        manager.start_workload("massive", validate(payload), partial(_execute, manager), output=manager.output / "massive")
    elif path == PREFIX + "stop":
        manager.cancel("massive")
    else:
        return False
    handler.send_json({"ok": True}, HTTPStatus.ACCEPTED)
    return True


def _execute(manager: "RunManager", run: "Run") -> None:
    process = None
    error = None
    events_path = run.directory / EVENTS
    logs_path = run.directory / "massive.log"
    cmd = [sys.executable, "-m", __package__, "--output", str(run.directory)]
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
        if not run.stop.is_set() and (process.returncode or not (run.directory / RESULTS).is_file()):
            raise RuntimeError("MASSIVE exited before writing its results. See its run log.")
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)
    finally:
        try:
            terminate(process)
        except ProcessLookupError:
            pass
        manager.finish(run, error)
