"""Run the local federated training console with `python -m fedlora.dashboard`."""

import argparse
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from uuid import uuid4

from .baselines import FEDERATED_METHODS, FIXED_RANK_METHODS, ROUND_METHODS
from .chat import available_models, generate, logger as chat_logger, missing_training_packages, parse_chat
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
CHAT_LOG = "chat.log"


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
        self.thread: Thread | None = None

    def start(self, request: dict) -> None:
        settings = validate_settings(request, self.app.parent)
        with self.lock:
            if self.run and self.run.status in ACTIVE:
                raise RuntimeError("A run is already active.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            directory = self.output / run_id
            directory.mkdir(parents=True)
            self.run = Run(run_id, directory, settings)
            self.thread = Thread(target=self._execute, args=(self.run,), daemon=True)
            self.thread.start()

    def cancel(self) -> None:
        with self.lock:
            if not self.run or self.run.status not in ACTIVE:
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

    def snapshot(self, run_id: str = "", event_after: int = 0, log_after: int = 0) -> dict:
        with self.lock:
            run = self.run
            if run is None:
                return {"run": None, "events": [], "logs": []}
            reset = run_id != run.id
            return {
                "run": {
                    "id": run.id, "flower_id": run.flower_id, "status": run.status,
                    "started_at": run.started_at, "ended_at": run.ended_at, "error": run.error,
                    "settings": run.settings,
                    "checkpoint": run.status == "completed" and (run.directory / CHECKPOINT_NAME).is_file(),
                },
                "events": run.events[0 if reset else event_after:],
                "logs": run.logs[0 if reset else log_after:],
            }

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
            if run.flower_id is None:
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
            with self.lock:
                run.error = error
                run.status = "stopped" if run.stop.is_set() else "failed" if error else "completed"
                run.ended_at = time()


def handler_for(manager: RunManager):
    generation = Lock()
    chat_log = manager.output / CHAT_LOG
    assets = {
        route: ((STATIC / file).read_bytes(), f"{kind}; charset=utf-8")
        for route, file, kind in (
            ("/", "index.html", "text/html"), ("/app.js", "app.js", "text/javascript"),
            ("/styles.css", "styles.css", "text/css"), ("/chat.js", "chat.js", "text/javascript"),
        )
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_data(self, data: bytes, kind: str, status: int = 200, filename: str = "") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, data: dict, status: int = 200) -> None:
            self.send_data(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/options":
                splits = prepared_dolly_splits(manager.app.parent)
                defaults = DEFAULTS | {"dataset-dir": splits[0] if splits else ""}
                self.send_json({"defaults": defaults, "datasets": splits})
            elif url.path == "/api/chat/models":
                missing = missing_training_packages()
                models = [model.describe() for model in available_models(manager.output)]
                chat_logger.info(
                    "catalog loaded models=%d checkpoints=%d missing=%s",
                    len(models), sum(bool(model["run_id"]) for model in models), ",".join(missing) or "none",
                )
                self.send_json({"ready": not missing, "missing": missing, "models": models})
            elif url.path == "/api/chat/logs":
                self.send_json({"lines": list(deque(self.chat_log_lines(chat_log), maxlen=350))})
            elif url.path == "/api/export/chat":
                text = "".join(self.chat_log_lines(chat_log))
                self.send_data(text.encode(), "text/plain; charset=utf-8", filename=CHAT_LOG)
            elif url.path == "/api/run":
                query = parse_qs(url.query)
                try:
                    event_after = max(0, int(query.get("events", ["0"])[0]))
                    log_after = max(0, int(query.get("logs", ["0"])[0]))
                except ValueError:
                    self.send_json({"error": "Invalid event or log cursor."}, HTTPStatus.BAD_REQUEST)
                    return
                self.send_json(manager.snapshot(query.get("run", [""])[0], event_after, log_after))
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

        @staticmethod
        def chat_log_lines(path):
            try:
                with path.open(encoding="utf-8", errors="replace") as stream:
                    yield from stream
            except FileNotFoundError:
                return

        def stream_chat(self, payload):
            request_id = uuid4().hex[:8]
            try:
                chat = parse_chat(payload)
                source = next((model for model in available_models(manager.output) if model.id == chat.model), None)
                if source is None:
                    raise ValueError("This chat model is no longer available. Choose another model.")
                if chat.prompt_mode == "dolly" and not source.config.dolly:
                    raise ValueError("Dolly instruction mode requires a Dolly-trained checkpoint.")
                missing = missing_training_packages()
                if missing:
                    raise ValueError(f"Missing chat packages: {', '.join(missing)}. Install the project's training extra.")
            except ValueError as error:
                chat_logger.warning("request=%s rejected reason=%s", request_id, error)
                raise
            # A cancelled stream can still be unwinding in its request thread.
            if not generation.acquire(timeout=3):
                chat_logger.warning("request=%s model=%s busy", request_id, source.id)
                raise RuntimeError("Another response is generating. Try again when it finishes.")
            start = monotonic()
            chat_logger.info(
                "request=%s model=%s generation requested turns=%d max_tokens=%d temperature=%g",
                request_id, source.id, (len(chat.messages) + 1) // 2, chat.max_tokens, chat.temperature,
            )

            def write(event):
                self.wfile.write(json.dumps(event, ensure_ascii=True).encode() + b"\n")
                self.wfile.flush()

            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                with closing(generate(
                    source, chat.messages, chat.max_tokens, chat.temperature,
                    prompt_mode=chat.prompt_mode, adapter_strength=chat.adapter_strength,
                )) as events:
                    for event in events:
                        if event["type"] == "start":
                            chat_logger.info(
                                "request=%s generation started prompt_tokens=%d limit=%d mode=%s adapter_strength=%g",
                                request_id, event["prompt_tokens"], event["max_tokens"],
                                event["prompt_mode"], event["adapter_strength"],
                            )
                        write(event)
                        if event["type"] == "done":
                            chat_logger.info(
                                "request=%s generation finished tokens=%d seconds=%.3f elapsed=%.3f",
                                request_id, event["tokens"], event["seconds"], monotonic() - start,
                            )
            except (BrokenPipeError, ConnectionResetError):
                chat_logger.info("request=%s client disconnected seconds=%.3f", request_id, monotonic() - start)
            except Exception as error:
                chat_logger.exception("request=%s model=%s inference failed", request_id, source.id)
                try:
                    write({"type": "error", "message": f"{error} (request {request_id})"})
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                generation.release()

        def do_POST(self):
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Send an application/json request.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16_384:
                    raise ValueError("Invalid request length.")
                payload = json.loads(self.rfile.read(length))
                if self.path == "/api/chat":
                    self.stream_chat(payload)
                    return
                if self.path == "/api/run":
                    manager.start(payload)
                elif self.path == "/api/stop":
                    manager.cancel()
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


def configure_chat_logging(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(output / CHAT_LOG, maxBytes=512_000, backupCount=2, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    chat_logger.setLevel(logging.INFO)
    chat_logger.propagate = False
    for target in (handler, logging.StreamHandler()):
        target.setFormatter(formatter)
        chat_logger.addHandler(target)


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
