"""Run the local federated training console with `python -m fedlora.dashboard`."""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from uuid import uuid4

from .aggregation import FIXED_RANK_METHODS, FLOWER_METHODS, ROUND_METHODS
from .demos.llama import MODEL as LLAMA_MODEL
from .demos.massive import console as massive_demo
from .demos.processes import terminate
from .distributed import local_console
from .inference.http import CHAT_LOG, InferenceHandler, chat_assets, chat_logger, configure_chat_logging
from .checkpoint import CHECKPOINT_NAME
from .local_cache import use_prepared_hf_cache
from .profiles import OUTAGE_PATTERNS, PRECISION_PROFILES, configure_devices, device_profiles


MODELS = {
    "tinystories": "TinyStories GPT-Neo · 3.75M",
    "tinystories-2k": "TinyStories 2K",
    LLAMA_MODEL: "TinyStories LLaMA · 15M",
    "gpt-neo": "Tiny GPT-Neo · 125K",
    "fixture": "Linear LoRA fixture",
}
DOLLY_MODELS = {"tinystories", "tinystories-2k", LLAMA_MODEL}
LLAMA_FILES = ("base.json", "base_weights.npz", "config.json", "tokenizer.json")
DEFAULTS = {
    "model": LLAMA_MODEL, "method": "compact", "transport-mode": "trace",
    "outages": "correlated", "dropout-rate": 0.3, "ticks": 4, "seed": 17,
    "example-cap": 3000, "clip-norm": 0.5, "staleness-power": 1.0,
    "dataset-dir": "", "max-length": 128, "eval-max-examples": 24, "learning-rate": 0.005,
    "llama-source": "", "llama-bundle": "",
    "precision-profile": "fp32", "buffer-size": 3, "buffer-wait-ticks": 1,
    "max-staleness": 2, "live-reply-timeout": 120.0, "live-buffer-wait": 1.0,
    "live-reply-delay": 0.0, "measure": True, "workers": 1,
    "device-ranks": [16, 8, 8, 4, 2], "device-steps": [8, 4, 4, 2, 1],
    "device-delays": [0, 0, 1, 1, 2],
}
INT_BOUNDS = {
    "ticks": (1, 100), "seed": (0, 2**32 - 1), "max-length": (16, 2048),
    "eval-max-examples": (0, 100_000), "example-cap": (0, 1_000_000),
    "buffer-size": (1, 5), "buffer-wait-ticks": (0, 100),
    "max-staleness": (0, 100), "workers": (1, 5),
}
FLOAT_BOUNDS = {
    "dropout-rate": (0, 1), "clip-norm": (0, 1_000_000), "staleness-power": (0, 20),
    "learning-rate": (0.00000001, 1), "live-reply-timeout": (0.1, 3600),
    "live-buffer-wait": (0, 300), "live-reply-delay": (0, 300),
}
ACTIVE = {"starting", "running", "stopping"}
DEVICE_KEYS = ("device-ranks", "device-steps", "device-delays")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RUN_ID = re.compile(r"Successfully started run (\d+)")
STATIC = Path(__file__).with_name("dashboard_ui")


def prepared_dolly_splits(root: Path) -> list[str]:
    return sorted(
        str(path.parent.relative_to(root))
        for path in (root / "outputs").glob("*/splits.json")
        if path.with_name("dataset.jsonl").is_file()
    )


def prepared_llama_paths(root: Path) -> dict[str, str]:
    for manifest in sorted((root / "outputs").glob("*/bundle/base.json")):
        bundle = manifest.parent
        source = bundle.parent / "hf"
        if (source / "model.safetensors").is_file() and all((bundle / name).is_file() for name in LLAMA_FILES):
            return {"llama-source": str(source.relative_to(root)), "llama-bundle": str(bundle.relative_to(root))}
    return {}


def prepared_validation_file(root: Path) -> str:
    """Return the first prepared Dolly validation JSONL, relative to the repository root."""
    for path in sorted((root / "outputs").glob("**/validation.jsonl")):
        if path.is_file():
            return str(path.relative_to(root))
    return ""


def prepared_dataset_dir(root: Path, validation: str = "") -> str:
    """Return a prepared directory of client-*.jsonl shards for dataset requests."""
    if validation:
        directory = (root / validation).parent
        if any(directory.glob("client-*.jsonl")):
            return str(directory.relative_to(root))
    for shard in sorted((root / "outputs").glob("**/client-*.jsonl")):
        if shard.is_file():
            return str(shard.parent.relative_to(root))
    return ""


def validate_settings(request: dict, root: Path) -> dict:
    if not isinstance(request, dict) or request.keys() - DEFAULTS.keys():
        raise ValueError("Send a JSON object containing supported training settings.")
    settings = DEFAULTS | request
    for key, choices in (
        ("model", MODELS), ("method", FLOWER_METHODS), ("transport-mode", ("trace", "live")),
        ("outages", OUTAGE_PATTERNS), ("precision-profile", PRECISION_PROFILES),
    ):
        if settings[key] not in choices:
            raise ValueError(f"Invalid {key}.")
    for key, (minimum, maximum) in INT_BOUNDS.items():
        value = settings[key]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}.")
    for key, (minimum, maximum) in FLOAT_BOUNDS.items():
        value = settings[key]
        if type(value) not in (float, int) or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be from {minimum} to {maximum}.")
        settings[key] = float(value)
    if type(settings["measure"]) is not bool:
        raise ValueError("Influence measurement must be on or off.")

    fixed_rank = 8 if settings["method"] in FIXED_RANK_METHODS else None
    if fixed_rank and "device-ranks" not in request:
        settings["device-ranks"] = [fixed_rank] * 5
    for key in DEVICE_KEYS:
        values = settings[key]
        if not isinstance(values, list) or len(values) != 5 or any(type(n) is not int for n in values):
            raise ValueError(f"{key} needs five integers.")
    configure_devices(
        device_profiles(fixed_rank=fixed_rank), *(",".join(map(str, settings[k])) for k in DEVICE_KEYS),
        fixed_rank=fixed_rank,
    )

    model, transport, method = (settings[key] for key in ("model", "transport-mode", "method"))
    if model in ("fixture", LLAMA_MODEL) and settings["precision-profile"] != "fp32":
        raise ValueError(f"{MODELS[model]} requires FP32.")
    if transport == "live" and method in ROUND_METHODS:
        raise ValueError("Live arrivals require Auto, Compact SVD, or Dense SVD.")
    if transport == "live" and settings["outages"] != "none":
        raise ValueError("Seeded outages are available in trace mode. Live arrivals use actual timeouts.")
    dataset = settings["dataset-dir"]
    if model in DOLLY_MODELS and "dataset-dir" not in request:
        dataset = next(iter(prepared_dolly_splits(root)), "")
    if not isinstance(dataset, str) or any(ord(char) < 32 for char in dataset):
        raise ValueError("Enter a local Dolly split directory.")
    if dataset:
        if model not in DOLLY_MODELS:
            raise ValueError("Prepared Dolly splits require a TinyStories model.")
        path = (root / Path(dataset).expanduser()).resolve()
        if not all((path / file).is_file() for file in ("dataset.jsonl", "splits.json")):
            raise ValueError("The Dolly split directory needs dataset.jsonl and splits.json.")
        settings["dataset-dir"] = str(path)
    elif model in DOLLY_MODELS:
        raise ValueError("Select a prepared Dolly split directory for TinyStories training.")
    if model == LLAMA_MODEL:
        if settings["max-length"] > 256:
            raise ValueError("TinyStories LLaMA supports a maximum sequence length of 256.")
        detected = prepared_llama_paths(root) if not {"llama-source", "llama-bundle"} <= request.keys() else {}
        for key, label, files in (
            ("llama-source", "LLaMA source", ("model.safetensors",)),
            ("llama-bundle", "LLaMA bundle", LLAMA_FILES),
        ):
            value = request.get(key, detected.get(key, ""))
            if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
                raise ValueError(f"Enter the {label} directory.")
            directory = (root / Path(value).expanduser()).resolve()
            missing = [name for name in files if not (directory / name).is_file()]
            if missing:
                raise ValueError(f"The {label} directory is missing {', '.join(missing)}.")
            settings[key] = str(directory)
    else:
        settings["llama-source"] = settings["llama-bundle"] = ""
    return settings


def write_run_config(path: Path, settings: dict, telemetry_path: Path) -> None:
    values = {key: value for key, value in settings.items() if key not in (*DEVICE_KEYS, "workers")}
    values.update({key: ",".join(map(str, settings[key])) for key in DEVICE_KEYS})
    values["telemetry-path"] = str(telemetry_path)
    values["checkpoint-path"] = str(path.with_name(CHECKPOINT_NAME))
    if settings["model"] == "tinystories":
        values["tinystories-demo"] = True
    if settings["model"] == LLAMA_MODEL:
        values["llama-adapters"] = str(path.with_name("adapters"))
    path.write_text(
        "".join(f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in values.items()),
        encoding="utf-8",
    )


@dataclass
class Run:
    id: str
    directory: Path
    settings: dict
    workload: str = "flower"
    status: str = "starting"
    flower_id: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time)
    ended_at: float | None = None
    events: list[dict] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    stop: Event = field(default_factory=Event)


class RunManager:
    def __init__(
        self, app: Path, output: Path, flwr: str | None, superlink: str | None,
        *, tcp_defaults: dict | None = None, demo: str | None = None,
    ):
        if demo not in (None, "tinystories", "massive"):
            raise ValueError("demo must be tinystories or massive")
        self.app = app
        self.output = output
        self.flwr = flwr
        self.superlink = superlink
        detected = prepared_llama_paths(app.parent)
        validation = prepared_validation_file(app.parent)
        if validation:
            detected["validation-file"] = validation
        dataset = prepared_dataset_dir(app.parent, validation)
        if dataset:
            detected["dataset-dir"] = dataset
        self.tcp_defaults = detected | (tcp_defaults or {})
        self.demo = demo
        self.lock = Lock()
        self.run: Run | None = None
        self.runs: dict[str, Run] = {}
        self.thread: Thread | None = None

    def start(self, request: dict) -> None:
        if not self.flwr or not self.superlink:
            raise RuntimeError(
                "Flower runtime not found. Install the project's Flower dependencies to start Flower runs; "
                "the TCP server view does not need them."
            )
        self.start_workload("flower", validate_settings(request, self.app.parent), self._execute)

    def start_workload(
        self, workload: str, settings: dict, execute: Callable[[Run], None], *, output: Path | None = None,
    ) -> None:
        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise RuntimeError("A run is already active.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            directory = (output if output is not None else self.output) / run_id
            directory.mkdir(parents=True)
            run = Run(run_id, directory, settings, workload)
            thread = Thread(target=execute, args=(run,), daemon=True)
            thread.start()
            self.run = self.runs[workload] = run
            self.thread = thread

    def cancel(self, workload: str | None = None) -> None:
        with self.lock:
            if not self.run or self.run.status not in ACTIVE or workload and self.run.workload != workload:
                raise RuntimeError("There is no active run to stop.")
            self.run.status = "stopping"
            self.run.stop.set()

    def close(self) -> None:
        try:
            self.cancel()
        except RuntimeError:
            pass
        if self.thread:
            self.thread.join()

    def snapshot(
        self, run_id: str = "", event_after: int = 0, log_after: int = 0, *,
        workload: str = "flower", describe: Callable[[Run], dict] | None = None,
    ) -> dict:
        with self.lock:
            run = self.runs.get(workload)
            active = self.run.workload if self.run and self.run.status in ACTIVE else None
            if run is None:
                return {"run": None, "events": [], "logs": [], "active": active}
            reset = run_id != run.id
            details = describe(run) if describe else {
                "checkpoint": run.settings["model"] == "tinystories" and run.status == "completed"
                and (run.directory / CHECKPOINT_NAME).is_file(),
                "llama_adapter_path": str(run.directory / "adapters") if run.settings["model"] == LLAMA_MODEL
                and (run.directory / "adapters" / "latest.json").is_file() else "",
                "base_ready": False,
            }
            return {
                "run": {
                    "id": run.id, "flower_id": run.flower_id, "status": run.status,
                    "started_at": run.started_at, "ended_at": run.ended_at, "error": run.error,
                    "settings": run.settings,
                    **details,
                },
                "events": run.events[0 if reset else event_after:],
                "logs": run.logs[0 if reset else log_after:],
                "active": active,
            }

    def last_run(self, workload: str) -> Run | None:
        with self.lock:
            return self.runs.get(workload)

    def drain(self, run: Run, events, logs, *, started_event: str | None = None) -> None:
        new_events = []
        new_logs = []
        for stream, entries, decode in (
            (events, new_events, json.loads), (logs, new_logs, lambda s: ANSI.sub("", s.rstrip())),
        ):
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith("\n"):
                    stream.seek(offset)
                    break
                entries.append(decode(line))
        with self.lock:
            run.events.extend(new_events)
            run.logs.extend(new_logs)
            if started_event:
                if run.status == "starting" and any(event["event"] == started_event for event in new_events):
                    run.status = "running"
            elif run.flower_id is None:
                for line in new_logs:
                    match = RUN_ID.search(line)
                    if match:
                        run.flower_id = match[1]
                        if run.status == "starting":
                            run.status = "running"
                        break

    def _connect(self, env: dict, run: Run, address: str) -> subprocess.Popen:
        with (run.directory / "superlink.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    self.superlink, "--insecure", "--simulation", "--isolation", "subprocess",
                    "--host", "127.0.0.1", "--port", address.rsplit(":", 1)[1],
                ],
                stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
        return process

    def _execute(self, run: Run) -> None:
        link = cli = None
        error = None
        try:
            if not self.flwr or not self.superlink:
                raise RuntimeError(
                    "Flower runtime not found. Install the project's Flower dependencies to start Flower runs; "
                    "the TCP server view does not need them."
                )
            with socket.socket() as reserved:
                reserved.bind(("127.0.0.1", 0))
                address = f"127.0.0.1:{reserved.getsockname()[1]}"
            home = run.directory / "flower"
            home.mkdir()
            (home / "config.toml").write_text(
                '[superlink]\ndefault = "dashboard"\n\n[superlink.dashboard]\n'
                f'address = "{address}"\ninsecure = true\n',
                encoding="utf-8",
            )
            env = os.environ | {
                "PATH": str(Path(self.flwr).parent) + os.pathsep + os.environ.get("PATH", ""),
                "FLWR_HOME": str(home), "FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION": "1",
                "FLWR_DISABLE_UPDATE_CHECK": "1", "PYTHONUNBUFFERED": "1",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
            }
            events_path = run.directory / "events.jsonl"
            logs_path = run.directory / "flower.log"
            config_path = run.directory / "run.toml"
            events_path.touch()
            write_run_config(config_path, run.settings, events_path)
            link = self._connect(env, run, address)
            deadline = monotonic() + 30
            while not run.stop.is_set():
                if link.poll() is not None or monotonic() > deadline:
                    raise RuntimeError("SuperLink could not start. See the Flower log.")
                try:
                    with urlopen(f"http://{address}/health", timeout=0.5):
                        break
                except (URLError, TimeoutError):
                    run.stop.wait(0.15)
            if run.stop.is_set():
                return
            federation = (
                "num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0 "
                f"init-args-num-cpus={run.settings['workers']}"
            )
            with logs_path.open("wb") as output:
                cli = subprocess.Popen(
                    [
                        self.flwr, "run", str(self.app), "--stream",
                        "--federation-config", federation, "--run-config", str(config_path),
                    ],
                    cwd=self.app.parent, stdout=output, stderr=subprocess.STDOUT,
                    env=env, start_new_session=True,
                )
            with events_path.open(encoding="utf-8") as events, logs_path.open(encoding="utf-8", errors="replace") as logs:
                while cli.poll() is None and not run.stop.wait(0.12):
                    self.drain(run, events, logs)
                    if link.poll() is not None:
                        raise RuntimeError("SuperLink exited while training.")
                self.drain(run, events, logs)
                if run.stop.is_set() and run.flower_id:
                    try:
                        result = subprocess.run(
                            [self.flwr, "stop", run.flower_id], capture_output=True, text=True,
                            timeout=10, env=env, cwd=self.app.parent,
                        )
                        with self.lock:
                            run.logs.extend(ANSI.sub("", result.stdout + result.stderr).splitlines())
                        if result.returncode == 0:
                            try:
                                cli.wait(timeout=4)
                            except subprocess.TimeoutExpired:
                                pass
                    except subprocess.TimeoutExpired:
                        pass
                    self.drain(run, events, logs)
                if not run.stop.is_set() and (cli.returncode or not any(e["event"] == "final" for e in run.events)):
                    raise RuntimeError("Flower exited before training completed. Check the log for details.")
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
            if not run.flower_id and (run.directory / "superlink.log").is_file():
                extra = (run.directory / "superlink.log").read_text(errors="replace").splitlines()[-35:]
                with self.lock:
                    run.logs.extend(ANSI.sub("", line) for line in extra)
        finally:
            for process in (cli, link):
                try:
                    terminate(process)
                except ProcessLookupError:
                    pass
            self.finish(run, error)

    def finish(self, run: Run, error: str | None) -> None:
        with self.lock:
            run.error = error
            run.status = "stopped" if run.stop.is_set() else "failed" if error else "completed"
            run.ended_at = time()


def handler_for(manager: RunManager):
    assets = chat_assets(STATIC / "index.html", STATIC / "styles.css")
    page, kind = assets["/"]
    page = page.replace(b"<!-- LOCAL_TCP_PANEL -->", (STATIC / "local_tcp.html").read_bytes())
    initial = {"tinystories": "local-tcp", "massive": "massive"}.get(manager.demo)
    if initial:
        script = f'<script>if (!location.hash) location.hash = "#{initial}";</script>'.encode()
        page = page.replace(b"<!-- INITIAL_VIEW -->", script)
    assets["/"] = (page, kind)
    for script in ("app.js", "charts.js", "local_tcp.js"):
        assets[f"/{script}"] = ((STATIC / script).read_bytes(), "text/javascript; charset=utf-8")
    massive_demo.add_assets(assets)

    class Handler(InferenceHandler):
        model_output = log_dir = manager.output
        generation = Lock()

        def send_snapshot(self, raw_query: str, **options) -> None:
            query = parse_qs(raw_query)
            try:
                event_after = max(0, int(query.get("events", ["0"])[0]))
                log_after = max(0, int(query.get("logs", ["0"])[0]))
            except ValueError:
                self.send_json({"error": "Invalid event or log cursor."}, HTTPStatus.BAD_REQUEST)
                return
            self.send_json(manager.snapshot(query.get("run", [""])[0], event_after, log_after, **options))

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/options":
                splits = prepared_dolly_splits(manager.app.parent)
                defaults = DEFAULTS | {"dataset-dir": splits[0] if splits else ""} | prepared_llama_paths(manager.app.parent)
                self.send_json({"defaults": defaults, "datasets": splits, "models": MODELS, "methods": FLOWER_METHODS})
            elif self.inference_get(url.path):
                return
            elif url.path == "/api/run":
                self.send_snapshot(url.query)
            elif massive_demo.get(self, manager, url) or local_console.get(self, manager, url):
                return
            elif url.path in ("/api/export/events", "/api/export/log"):
                data = manager.snapshot()
                run = data["run"]
                if run is None:
                    self.send_json({"error": "Start a run to export its records."}, HTTPStatus.NOT_FOUND)
                elif url.path.endswith("events"):
                    self.send_data(
                        json.dumps(data, indent=2).encode(), "application/json", filename=f'{run["id"]}.json',
                    )
                else:
                    self.send_data(
                        "\n".join(data["logs"]).encode(), "text/plain; charset=utf-8",
                        filename=f'{run["id"]}.log',
                    )
            else:
                asset = assets.get(url.path)
                if asset is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self.send_data(*asset)

        def do_POST(self):
            try:
                payload = self.read_json()
                if self.path == "/api/chat":
                    self.stream_chat(payload)
                    return
                if self.path == "/api/run":
                    manager.start(payload)
                elif self.path == "/api/stop":
                    manager.cancel("flower")
                elif massive_demo.post(self, manager, self.path, payload) or local_console.post(self, manager, self.path, payload):
                    return
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
            except (ValueError, TypeError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            except OSError as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            else:
                self.send_json({"ok": True}, HTTPStatus.ACCEPTED)

    return Handler


def find_command(name: str) -> str:
    bin_path = Path(sys.executable).parent / name
    path = str(bin_path) if bin_path.is_file() else shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} was not found. Install this project's Flower dependencies first.")
    return path


def serve_dashboard(manager: RunManager, port: int, cache: Path | None = None) -> None:
    """Serve the dashboard and close its active run when the process exits."""
    with ThreadingHTTPServer(("127.0.0.1", port), handler_for(manager)) as server:
        configure_chat_logging(manager.output)
        print(f"Training console at http://127.0.0.1:{server.server_port}", flush=True)
        if cache is not None:
            print(f"Using prepared Hugging Face cache at {cache}", flush=True)
        chat_logger.info("chat diagnostics log=%s", manager.output / CHAT_LOG)

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            manager.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--app-dir", type=Path, default=Path("scripts"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dashboard"))
    args = parser.parse_args(argv)
    app = args.app_dir.resolve()
    if not (app / "pyproject.toml").is_file():
        parser.error("Run from the repository root or point --app-dir to the Flower app.")
    cache = use_prepared_hf_cache(app.parent)
    try:
        manager = RunManager(app, args.output.resolve(), find_command("flwr"), find_command("flower-superlink"))
    except RuntimeError as exc:
        parser.error(str(exc))
    serve_dashboard(manager, args.port, cache)


if __name__ == "__main__":
    main()
