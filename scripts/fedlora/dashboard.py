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

from .baselines import FEDERATED_METHODS, FIXED_RANK_METHODS, ROUND_METHODS
from .classification.data import DEVICES as CLASSIFICATION_DEVICES, examples as classification_examples
from .classification.model import PARAMETERS as CLASSIFICATION_PARAMETERS
from .classification.runtime import ADAPTER as CLASSIFICATION_ADAPTER, BASE as CLASSIFICATION_BASE
from .classification.runtime import METHODS as CLASSIFICATION_METHODS, compare_predictions
from .demos.classification import DEFAULTS as CLASSIFICATION_DEFAULTS
from .inference.http import CHAT_LOG, InferenceHandler, chat_assets, chat_logger, configure_chat_logging
from .checkpoint import CHECKPOINT_NAME
from .profiles import OUTAGE_PATTERNS, PRECISION_PROFILES, configure_devices, device_profiles


MODELS = ("fixture", "gpt-neo", "tinystories")
DEFAULTS = {
    "model": "tinystories", "method": "compact", "transport-mode": "trace",
    "outages": "correlated", "dropout-rate": 0.3, "ticks": 4, "seed": 17,
    "example-cap": 3000, "clip-norm": 0.5, "staleness-power": 1.0,
    "dataset-dir": "", "max-length": 128, "eval-max-examples": 24, "learning-rate": 0.005,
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


def validate_settings(request: dict, root: Path) -> dict:
    if not isinstance(request, dict) or request.keys() - DEFAULTS.keys():
        raise ValueError("Send a JSON object containing supported training settings.")
    settings = DEFAULTS | request
    for key, choices in (
        ("model", MODELS), ("method", FEDERATED_METHODS), ("transport-mode", ("trace", "live")),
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
    if model == "fixture" and settings["precision-profile"] != "fp32":
        raise ValueError("Choose a language model to use FP16 or mixed precision.")
    if transport == "live" and method in ROUND_METHODS:
        raise ValueError("Live arrivals require compact or dense SVD.")
    if transport == "live" and settings["outages"] != "none":
        raise ValueError("Seeded outages are available in trace mode. Live arrivals use actual timeouts.")
    dataset = settings["dataset-dir"]
    if model == "tinystories" and "dataset-dir" not in request:
        dataset = next(iter(prepared_dolly_splits(root)), "")
    if not isinstance(dataset, str) or any(ord(char) < 32 for char in dataset):
        raise ValueError("Enter a local Dolly split directory.")
    if dataset:
        if model != "tinystories":
            raise ValueError("Prepared Dolly splits require a TinyStories model.")
        path = (root / Path(dataset).expanduser()).resolve()
        if not all((path / file).is_file() for file in ("dataset.jsonl", "splits.json")):
            raise ValueError("The Dolly split directory needs dataset.jsonl and splits.json.")
        settings["dataset-dir"] = str(path)
    elif model == "tinystories":
        raise ValueError("Select a prepared Dolly split directory for TinyStories training.")
    return settings


def write_run_config(path: Path, settings: dict, telemetry_path: Path) -> None:
    values = {key: value for key, value in settings.items() if key not in (*DEVICE_KEYS, "workers")}
    values.update({key: ",".join(map(str, settings[key])) for key in DEVICE_KEYS})
    values["telemetry-path"] = str(telemetry_path)
    values["checkpoint-path"] = str(path.with_name(CHECKPOINT_NAME))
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


def terminate(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


class RunManager:
    def __init__(self, app: Path, output: Path, flwr: str, superlink: str):
        self.app = app
        self.output = output
        self.flwr = flwr
        self.superlink = superlink
        self.lock = Lock()
        self.run: Run | None = None
        self.runs: dict[str, Run] = {}
        self.thread: Thread | None = None

    def start(self, request: dict, workload: str = "flower") -> None:
        settings = (
            classification_settings(request) if workload == "classification"
            else validate_settings(request, self.app.parent)
        )
        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise RuntimeError("A run is already active.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            root = self.output / "classification" if workload == "classification" else self.output
            directory = root / run_id
            directory.mkdir(parents=True)
            self.run = self.runs[workload] = Run(run_id, directory, settings, workload)
            execute = self._execute_classification if workload == "classification" else self._execute
            self.thread = Thread(target=execute, args=(self.run,), daemon=True)
            self.thread.start()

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

    def snapshot(self, run_id: str = "", event_after: int = 0, log_after: int = 0, workload: str = "flower") -> dict:
        with self.lock:
            run = self.runs.get(workload)
            active = self.run.workload if self.run and self.run.status in ACTIVE else None
            if run is None:
                return {"run": None, "events": [], "logs": [], "active": active}
            reset = run_id != run.id
            checkpoint = CLASSIFICATION_ADAPTER if workload == "classification" else CHECKPOINT_NAME
            return {
                "run": {
                    "id": run.id, "flower_id": run.flower_id, "status": run.status,
                    "started_at": run.started_at, "ended_at": run.ended_at, "error": run.error,
                    "settings": run.settings,
                    "checkpoint": run.status == "completed" and (run.directory / checkpoint).is_file(),
                    "base_ready": workload == "classification" and (run.directory / CLASSIFICATION_BASE).is_file()
                    and any(event["event"] == "prepared" for event in run.events),
                },
                "events": run.events[0 if reset else event_after:],
                "logs": run.logs[0 if reset else log_after:],
                "active": active,
            }

    def classification_run(self) -> Run:
        with self.lock:
            run = self.runs.get("classification")
            if run is None or not any(event["event"] == "prepared" for event in run.events):
                raise RuntimeError("Start the classification demo to prepare a classifier.")
            return run

    def _drain(self, run: Run, events, logs) -> None:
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
            if run.workload == "classification":
                if run.status == "starting" and any(event["event"] == "listening" for event in new_events):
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
                    self._drain(run, events, logs)
                    if link.poll() is not None:
                        raise RuntimeError("SuperLink exited while training.")
                self._drain(run, events, logs)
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
                    self._drain(run, events, logs)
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
            self._finish(run, error)

    def _execute_classification(self, run: Run) -> None:
        process = None
        error = None
        events_path = run.directory / "events.jsonl"
        logs_path = run.directory / "classification.log"
        cmd = [sys.executable, "-m", "fedlora.demos.classification", "--output", str(run.directory)]
        for key, value in run.settings.items():
            cmd.extend((f"--{key}", str(value)))
        env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        try:
            with logs_path.open("wb") as output:
                process = subprocess.Popen(
                    cmd, cwd=self.app.parent, stdout=output, stderr=subprocess.STDOUT,
                    env=env, start_new_session=True,
                )
            while not events_path.exists() and process.poll() is None and not run.stop.wait(0.05):
                pass
            if events_path.exists():
                with events_path.open(encoding="utf-8") as events, logs_path.open(encoding="utf-8", errors="replace") as logs:
                    while process.poll() is None and not run.stop.wait(0.1):
                        self._drain(run, events, logs)
                    self._drain(run, events, logs)
            else:
                with self.lock:
                    run.logs.extend(logs_path.read_text(errors="replace").splitlines())
            if not run.stop.is_set() and (process.returncode or not (run.directory / "results.json").is_file()):
                raise RuntimeError("The classification demo exited early. See its run log.")
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
        finally:
            try:
                terminate(process)
            except ProcessLookupError:
                pass
            self._finish(run, error)

    def _finish(self, run: Run, error: str | None) -> None:
        with self.lock:
            run.error = error
            run.status = "stopped" if run.stop.is_set() else "failed" if error else "completed"
            run.ended_at = time()


def classification_settings(request: dict) -> dict:
    if not isinstance(request, dict):
        raise ValueError("Send classification settings as a JSON object.")
    values = {name: request.get(name, default) for name, default in CLASSIFICATION_DEFAULTS.items()}
    if type(values["rounds"]) is not int or not 1 <= values["rounds"] <= 20:
        raise ValueError("Choose 1–20 rounds.")
    if type(values["seed"]) is not int or not 0 <= values["seed"] < 2**32:
        raise ValueError("Choose an unsigned 32-bit seed.")
    if values["method"] not in CLASSIFICATION_METHODS:
        raise ValueError("Choose a supported aggregation method.")
    if type(values["dropout"]) not in (int, float) or not 0 <= values["dropout"] <= 1:
        raise ValueError("Choose a dropout rate between 0 and 100%.")
    return values


def handler_for(manager: RunManager):
    assets = chat_assets(STATIC / "index.html", STATIC / "styles.css")
    markup, content_type = assets["/"]
    assets["/"] = (
        markup.replace(b"<!-- CLASSIFICATION_PANEL -->", (STATIC / "classification_panel.html").read_bytes()),
        content_type,
    )
    assets["/app.js"] = ((STATIC / "app.js").read_bytes(), "text/javascript; charset=utf-8")
    assets["/classification.js"] = ((STATIC / "classification.js").read_bytes(), "text/javascript; charset=utf-8")
    assets["/classification.css"] = ((STATIC / "classification.css").read_bytes(), "text/css; charset=utf-8")

    class Handler(InferenceHandler):
        model_output = log_dir = manager.output
        generation = Lock()

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/options":
                splits = prepared_dolly_splits(manager.app.parent)
                defaults = DEFAULTS | {"dataset-dir": splits[0] if splits else ""}
                self.send_json({"defaults": defaults, "datasets": splits})
            elif self.inference_get(url.path):
                return
            elif url.path == "/api/classification/options":
                self.send_json({
                    "defaults": CLASSIFICATION_DEFAULTS, "parameters": CLASSIFICATION_PARAMETERS,
                    "devices": [device.describe() for device in CLASSIFICATION_DEVICES], "examples": classification_examples(),
                })
            elif url.path in ("/api/run", "/api/classification/run"):
                query = parse_qs(url.query)
                try:
                    event_after = max(0, int(query.get("events", ["0"])[0]))
                    log_after = max(0, int(query.get("logs", ["0"])[0]))
                except ValueError:
                    self.send_json({"error": "Invalid event or log cursor."}, HTTPStatus.BAD_REQUEST)
                    return
                workload = "classification" if url.path.startswith("/api/classification") else "flower"
                self.send_json(manager.snapshot(query.get("run", [""])[0], event_after, log_after, workload))
            elif url.path == "/api/classification/export":
                try:
                    run = manager.classification_run()
                    records = (run.directory / "results.json").read_bytes() if run.status == "completed" else b""
                except (RuntimeError, FileNotFoundError):
                    records = b""
                if records:
                    self.send_data(records, "application/json", filename=f"{run.id}-classification.json")
                else:
                    self.send_json({"error": "Finish the classification run to export its results."}, HTTPStatus.NOT_FOUND)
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
                elif self.path == "/api/classification/run":
                    manager.start(payload, "classification")
                elif self.path == "/api/classification/stop":
                    manager.cancel("classification")
                elif self.path == "/api/classification/predict":
                    text = payload.get("text") if isinstance(payload, dict) else None
                    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
                        raise ValueError("Enter an incident report between 1 and 1,000 characters.")
                    self.send_json(compare_predictions(manager.classification_run().directory, text.strip()))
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--app-dir", type=Path, default=Path("scripts"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dashboard"))
    args = parser.parse_args()
    app = args.app_dir.resolve()
    if not (app / "pyproject.toml").is_file():
        parser.error("Run from the repository root or point --app-dir to the Flower app.")
    try:
        manager = RunManager(app, args.output.resolve(), find_command("flwr"), find_command("flower-superlink"))
    except RuntimeError as exc:
        parser.error(str(exc))

    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(manager)) as server:
        configure_chat_logging(manager.output)
        print(f"Training console at http://127.0.0.1:{server.server_port}", flush=True)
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


if __name__ == "__main__":
    main()
