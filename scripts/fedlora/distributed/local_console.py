"""Launch the standalone TCP server and client processes from the dashboard."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from ..aggregation import FEDERATED_METHODS, FIXED_RANK_METHODS
from ..checkpoint import CHECKPOINT_NAME
from ..demos.llama import MODEL as LLAMA_MODEL
from ..demos.processes import terminate
from ..profiles import CLIENT_PRECISIONS
from .server import IDENTITY, RANKS, SOCKET_MODELS

if TYPE_CHECKING:
    from ..dashboard import Run, RunManager

WORKLOAD = "local-tcp"
API = "/api/local-tcp/"
EVENTS = "events.jsonl"
CONFIG = "config.json"
SERVER_DEFAULTS = {
    "model": LLAMA_MODEL, "method": "compact", "port": 0, "ticks": 2, "seed": 17,
    "buffer-size": 3, "buffer-wait": 0.75, "reply-timeout": 120, "max-length": 64,
    "eval-max-examples": 24, "learning-rate": 0.005, "validation-file": "",
    "dataset-dir": "", "llama-source": "", "llama-bundle": "",
}
CLIENT_DEFAULTS = {
    "id": "", "rank": 8, "steps": 2, "examples": 20, "precision": "fp32",
    "reply-delay": 0, "dropout-rate": 0, "train-file": "",
}
DEFAULT_CLIENTS = [CLIENT_DEFAULTS | {"id": f"client-{index}", "rank": rank}
                   for index, rank in enumerate((4, 8, 16), start=1)]
MODELS = {
    "fixture": "Linear LoRA fixture", "gpt-neo": "Tiny GPT-Neo · 125K",
    "tinystories": "TinyStories GPT-Neo · 3.75M", LLAMA_MODEL: "TinyStories LLaMA · 15M",
}
DATA_MODELS = {"tinystories", LLAMA_MODEL}
MAX_CLIENTS = 16
_extra_lock = Lock()
_extra_clients: dict[str, list[tuple[str, subprocess.Popen]]] = {}
_extra_outputs: dict[str, object] = {}


def _command(role: str, flags: dict) -> list[str]:
    command = [sys.executable, "-m", f"{__package__}.{role}"]
    for key, value in flags.items():
        if value is True:
            command.append(f"--{key}")
        elif value is not False and value != "":
            command.extend((f"--{key}", str(value)))
    return command


def _environment() -> dict:
    return os.environ | {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
    }


def options(defaults: dict | None = None) -> dict:
    defaults = defaults or {}
    server = SERVER_DEFAULTS | {
        key: defaults[key] for key in SERVER_DEFAULTS if key in defaults
    }
    return {
        "server": server, "client": CLIENT_DEFAULTS, "max_clients": MAX_CLIENTS,
        "clients": DEFAULT_CLIENTS,
        "models": {name: MODELS[name] for name in SOCKET_MODELS}, "methods": FEDERATED_METHODS,
        "fixed_rank_methods": FIXED_RANK_METHODS, "ranks": RANKS, "precisions": CLIENT_PRECISIONS,
        "data_models": sorted(DATA_MODELS), "llama_model": LLAMA_MODEL,
    }


def _settings(request, defaults, section):
    if not isinstance(request, dict) or request.keys() - defaults.keys():
        raise ValueError(f"{section} contains unsupported settings.")
    return defaults | request


def _bounds(settings, bounds, section):
    for key, minimum, maximum, types in bounds:
        value = settings[key]
        if type(value) not in types or not minimum <= value <= maximum:
            label = key.replace("-", " ").capitalize()
            raise ValueError(f"{section} — {label} must be between {minimum} and {maximum}.")


def _path(value, root: Path, label: str, *, files=()) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError(f"Enter {label}.")
    try:
        path = (root / Path(value.strip()).expanduser()).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Could not resolve {label}.") from error
    valid = all((path / name).is_file() for name in files) if files else path.is_file()
    if not valid:
        expected = f"a directory containing {', '.join(files)}" if files else "an existing file"
        raise ValueError(f"Choose {expected} for {label}.")
    return str(path)


def _dataset_dir(value, root: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    if any(ord(char) < 32 for char in value):
        raise ValueError("Enter a valid dataset directory.")
    try:
        path = (root / Path(value.strip()).expanduser()).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("Could not resolve the dataset directory.") from error
    if not path.is_dir() or not any(path.glob("client-*.jsonl")):
        raise ValueError("Choose a directory containing client-*.jsonl training shards for the dataset directory.")
    return str(path)


def validate(payload, root: Path) -> dict:
    if not isinstance(payload, dict) or payload.keys() - {"server", "clients"}:
        raise ValueError("Send server settings and an optional local client roster.")
    server = _settings(payload.get("server", {}), SERVER_DEFAULTS, "Server")
    model, method = server["model"], server["method"]
    if model not in SOCKET_MODELS or method not in FEDERATED_METHODS:
        raise ValueError("Choose a supported TCP model and aggregation method.")
    raw_clients = payload.get("clients", DEFAULT_CLIENTS)
    if not isinstance(raw_clients, list) or len(raw_clients) > MAX_CLIENTS:
        raise ValueError(f"Choose up to {MAX_CLIENTS} local clients.")
    integer, number = (int,), (int, float)
    _bounds(server, (
        ("port", 0, 65535, integer), ("ticks", 1, 100, integer), ("seed", 0, 2**32 - 1, integer),
        ("buffer-size", 1, MAX_CLIENTS, integer), ("buffer-wait", 0, 300, number),
        ("reply-timeout", 0.1, 3600, number), ("max-length", 16, 256 if model == LLAMA_MODEL else 2048, integer),
        ("eval-max-examples", 0, 100_000, integer), ("learning-rate", 0.00000001, 1, number),
    ), "Server")
    with_data = model in DATA_MODELS
    llama = model == LLAMA_MODEL
    server["validation-file"] = _path(server["validation-file"], root, "the validation JSONL") if with_data else ""
    server["dataset-dir"] = _dataset_dir(server["dataset-dir"], root) if with_data else ""
    for key, files in (
        ("llama-source", ("model.safetensors",)),
        ("llama-bundle", ("base.json", "base_weights.npz", "config.json", "tokenizer.json")),
    ):
        server[key] = _path(server[key], root, key.replace("-", " "), files=files) if llama else ""

    clients = []
    names = set()
    for index, request in enumerate(raw_clients, start=1):
        label = f"Client {index}"
        defaults = CLIENT_DEFAULTS | {"id": f"client-{index}"}
        client = _settings(request, defaults, label)
        name = client["id"]
        if not isinstance(name, str) or not IDENTITY.fullmatch(name):
            raise ValueError(f"{label} needs an ID of 1–64 letters, digits, dots, hyphens, or underscores.")
        if name in names:
            raise ValueError(f"Client ID {name} appears more than once.")
        names.add(name)
        if type(client["rank"]) is not int or client["rank"] not in RANKS:
            raise ValueError(f"{label} needs rank 2, 4, 8, or 16.")
        if method in FIXED_RANK_METHODS:
            client["rank"] = 8
        precisions = ("fp32",) if llama or model == "fixture" else CLIENT_PRECISIONS
        if client["precision"] not in precisions:
            raise ValueError(f"{label} needs {' or '.join(precisions)} precision for this model.")
        _bounds(client, (
            ("steps", 1, 64, integer), ("examples", 1, 1_000_000, integer),
            ("reply-delay", 0, 300, number), ("dropout-rate", 0, 1, number),
        ), label)
        if with_data:
            value = client["train-file"]
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{label} — Training shard must be a path or blank.")
            if isinstance(value, str) and value.strip():
                client["train-file"] = _path(value, root, f"{label}'s training JSONL")
            else:
                if not server["dataset-dir"]:
                    raise ValueError(f"{label} needs a training JSONL or the server dataset directory.")
                client["train-file"] = ""
        else:
            client["train-file"] = ""
        clients.append(client)
    return {"server": server, "clients": clients}


def _describe(run: "Run") -> dict:
    checkpoint = run.directory / CHECKPOINT_NAME
    adapters = run.directory / "adapters"
    has_checkpoint = checkpoint.is_file()
    return {
        "checkpoint": has_checkpoint,
        "checkpoint_path": str(checkpoint) if has_checkpoint else "",
        "llama_adapter_path": str(adapters) if (adapters / "latest.json").is_file() else "",
    }


def get(handler, manager: "RunManager", url) -> bool:
    if url.path == API + "options":
        handler.send_json(options(manager.tcp_defaults))
    elif url.path == API + "run":
        handler.send_snapshot(url.query, workload=WORKLOAD, describe=_describe)
    elif url.path in (API + "events", API + "config"):
        run = manager.last_run(WORKLOAD)
        name = EVENTS if url.path.endswith("/events") else CONFIG
        file = run.directory / name if run else None
        if file and file.is_file():
            kind = "application/x-ndjson" if name == EVENTS else "application/json"
            handler.send_data(file.read_bytes(), kind, filename=f"{run.id}-{name}")
        else:
            handler.send_json({"error": "Start a TCP run to download its records."}, HTTPStatus.NOT_FOUND)
    else:
        return False
    return True


def _launch_client(manager: "RunManager", payload) -> None:
    run = manager.last_run(WORKLOAD)
    if run is None or run.status not in ("starting", "running") or run.stop.is_set():
        raise RuntimeError("Start the TCP server before adding a simulated client.")
    port = next(
        (event["port"] for event in reversed(list(run.events)) if event["event"] == "listening"), None,
    )
    if port is None:
        raise RuntimeError("Wait for the TCP server to start listening before adding a client.")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict) or payload.keys() - CLIENT_DEFAULTS.keys():
        raise ValueError("Send one client configuration with supported settings.")
    known = {client["id"] for client in run.settings.get("clients", [])}
    known.update(event.get("device") for event in list(run.events) if event.get("device"))
    with _extra_lock:
        known.update(name for name, _process in _extra_clients.get(run.id, []))
    client = CLIENT_DEFAULTS | payload
    if not client["id"]:
        index = 1
        while f"sim-{index}" in known:
            index += 1
        client["id"] = f"sim-{index}"
    checked = validate({"server": run.settings["server"], "clients": [client]}, manager.app.parent)["clients"][0]
    if checked["id"] in known:
        raise ValueError(f"Client ID {checked['id']} is already used by this server run.")
    flags = checked | {
        "host": "127.0.0.1", "port": port, "seed": run.settings["server"]["seed"],
        "llama-bundle": run.settings["server"]["llama-bundle"],
    }
    with _extra_lock:
        output = _extra_outputs.get(run.id)
        if output is None:
            raise RuntimeError("The TCP server is shutting down.")
        process = subprocess.Popen(
            _command("client", flags), cwd=manager.app.parent, env=_environment(), stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        _extra_clients.setdefault(run.id, []).append((checked["id"], process))


def post(handler, manager: "RunManager", path: str, payload) -> bool:
    if path == API + "run":
        config = validate(payload, manager.app.parent)
        manager.start_workload(WORKLOAD, config, partial(_execute, manager), output=manager.output / WORKLOAD)
    elif path == API + "stop":
        manager.cancel(WORKLOAD)
    elif path == API + "client":
        _launch_client(manager, payload)
    else:
        return False
    handler.send_json({"ok": True}, HTTPStatus.ACCEPTED)
    return True


def _execute(manager: "RunManager", run: "Run") -> None:
    children = {}
    error = None
    events_path = run.directory / EVENTS
    logs_path = run.directory / "tcp.log"
    server = run.settings["server"]
    clients = run.settings["clients"]
    env = _environment()

    def launch(name, role, flags, output):
        children[name] = subprocess.Popen(
            _command(role, flags), cwd=manager.app.parent, env=env, stdout=output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    streams = ExitStack()
    events = logs = None
    try:
        (run.directory / CONFIG).write_text(json.dumps(run.settings, indent=2) + "\n", encoding="utf-8")
        events_path.touch()
        flags = dict(server)
        flags.update({
            "listen": "0.0.0.0", "events": events_path, "dynamic": True,
        })
        if server["model"] == "tinystories":
            flags["checkpoint"] = run.directory / CHECKPOINT_NAME
        elif server["model"] == LLAMA_MODEL:
            flags["llama-adapters"] = run.directory / "adapters"
        output = streams.enter_context(logs_path.open("wb"))
        events = streams.enter_context(events_path.open(encoding="utf-8"))
        logs = streams.enter_context(logs_path.open(encoding="utf-8", errors="replace"))
        with _extra_lock:
            _extra_clients[run.id] = []
            _extra_outputs[run.id] = output
        launch("TCP server", "server", flags, output)
        port = None
        deadline = monotonic() + 30
        while not run.stop.is_set():
            manager.drain(run, events, logs, started_event="listening")
            listening = next((row for row in run.events if row["event"] == "listening"), None)
            if listening:
                port = listening["port"]
                break
            if children["TCP server"].poll() is not None or monotonic() >= deadline:
                raise RuntimeError("The TCP server could not start. Check the process log.")
            run.stop.wait(0.05)
        for client in clients:
            if run.stop.is_set():
                break
            launch(f"Client {client['id']}", "client", client | {
                "host": "127.0.0.1", "port": port, "seed": server["seed"],
                "llama-bundle": server["llama-bundle"],
            }, output)
        while not run.stop.is_set():
            manager.drain(run, events, logs, started_event="listening")
            statuses = {name: process.poll() for name, process in children.items()}
            for name, status in statuses.items():
                if status not in (None, 0):
                    raise RuntimeError(f"{name} exited with status {status}. Check the process log.")
            if all(status == 0 for status in statuses.values()):
                manager.drain(run, events, logs, started_event="listening")
                if not any(event["event"] == "final" for event in run.events):
                    raise RuntimeError("The TCP server exited before finalizing the run.")
                break
            run.stop.wait(0.1)
    except (OSError, RuntimeError, ValueError) as exc:
        error = str(exc)
    finally:
        with _extra_lock:
            extra = [process for _name, process in _extra_clients.pop(run.id, [])]
            _extra_outputs.pop(run.id, None)
        try:
            server_process = children.get("TCP server")
            if run.stop.is_set() and server_process is not None:
                try:
                    terminate(server_process, timeout=60)
                except ProcessLookupError:
                    pass
            for process in reversed(children.values()):
                try:
                    terminate(process)
                except ProcessLookupError:
                    pass
            for process in extra:
                try:
                    terminate(process)
                except ProcessLookupError:
                    pass
            if events is not None and logs is not None:
                manager.drain(run, events, logs, started_event="listening")
        except (OSError, ValueError) as exc:
            error = error or str(exc)
        finally:
            streams.close()
            manager.finish(run, error)
