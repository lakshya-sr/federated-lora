"""Mount the classification demo in the shared training dashboard."""

import os
import subprocess
import sys
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING

from ..processes import terminate
from .data import DEVICES, examples
from .model import PARAMETERS
from .runtime import ADAPTER, BASE, DEFAULTS, EVENTS, METHODS, RESULTS, compare_predictions

if TYPE_CHECKING:
    from ...dashboard import Run, RunManager


NAME = "classification"
UI = Path(__file__).with_name("ui")


def add_assets(assets: dict) -> None:
    markup, content_type = assets["/"]
    markup = markup.replace(
        b"<!-- DEMO_ASSETS -->",
        b'<link rel="stylesheet" href="/classification.css">\n  <script src="/classification.js" defer></script>',
    )
    markup = markup.replace(b"<!-- DEMO_NAV -->", (UI / "navigation.html").read_bytes().strip())
    markup = markup.replace(b"<!-- DEMO_PANEL -->", (UI / "classification_panel.html").read_bytes())
    assets["/"] = (markup, content_type)
    assets["/classification.js"] = ((UI / "classification.js").read_bytes(), "text/javascript; charset=utf-8")
    assets["/classification.css"] = ((UI / "classification.css").read_bytes(), "text/css; charset=utf-8")


def validate_settings(request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Send classification settings as a JSON object.")
    values = {name: request.get(name, default) for name, default in DEFAULTS.items()}
    if type(values["rounds"]) is not int or not 1 <= values["rounds"] <= 20:
        raise ValueError("Choose 1–20 rounds.")
    if type(values["seed"]) is not int or not 0 <= values["seed"] < 2**32:
        raise ValueError("Choose an unsigned 32-bit seed.")
    if values["method"] not in METHODS:
        raise ValueError("Choose a supported aggregation method.")
    if type(values["dropout"]) not in (int, float) or not 0 <= values["dropout"] <= 1:
        raise ValueError("Choose a dropout rate between 0 and 100%.")
    return values


def _prepared(run: "Run") -> bool:
    return (run.directory / BASE).is_file() and any(event["event"] == "prepared" for event in run.events)


def _describe(run: "Run") -> dict:
    return {
        "checkpoint": run.status == "completed" and (run.directory / ADAPTER).is_file(),
        "base_ready": _prepared(run),
    }


def handle_get(handler, manager: "RunManager", url) -> bool:
    if url.path == "/api/classification/options":
        handler.send_json({
            "defaults": DEFAULTS, "parameters": PARAMETERS,
            "devices": [device.describe() for device in DEVICES], "examples": examples(),
        })
    elif url.path == "/api/classification/run":
        handler.send_snapshot(url.query, workload=NAME, describe=_describe)
    elif url.path == "/api/classification/export":
        run = manager.last_run(NAME)
        records = b""
        if run and run.status == "completed":
            try:
                records = (run.directory / RESULTS).read_bytes()
            except FileNotFoundError:
                pass
        if records:
            handler.send_data(records, "application/json", filename=f"{run.id}-classification.json")
        else:
            handler.send_json({"error": "Finish the classification run to export its results."}, HTTPStatus.NOT_FOUND)
    else:
        return False
    return True


def handle_post(handler, manager: "RunManager", path: str, payload) -> bool:
    if path == "/api/classification/predict":
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
            raise ValueError("Enter an incident report between 1 and 1,000 characters.")
        run = manager.last_run(NAME)
        if run is None or not _prepared(run):
            raise RuntimeError("Start the classification demo to prepare a classifier.")
        handler.send_json(compare_predictions(run.directory, text.strip()))
        return True
    if path == "/api/classification/run":
        manager.start_workload(NAME, validate_settings(payload), partial(_execute, manager), output=manager.output / NAME)
    elif path == "/api/classification/stop":
        manager.cancel(NAME)
    else:
        return False
    handler.send_json({"ok": True}, HTTPStatus.ACCEPTED)
    return True


def _execute(manager: "RunManager", run: "Run") -> None:
    process = None
    error = None
    events_path = run.directory / EVENTS
    logs_path = run.directory / "classification.log"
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
            raise RuntimeError("The classification demo exited early. See its run log.")
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)
    finally:
        try:
            terminate(process)
        except ProcessLookupError:
            pass
        manager.finish(run, error)
