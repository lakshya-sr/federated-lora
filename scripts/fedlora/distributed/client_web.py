"""Loopback controls for the standalone TCP client."""

import json
import re
from argparse import Namespace
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from time import time

from .training import ClientStopped

UI = Path(__file__).with_name("client_ui")
FIELDS = ("host", "port", "device_id", "rank", "steps", "train_file", "llama_bundle")


def settings_from(defaults: dict, data: dict) -> dict:
    if not isinstance(data, dict) or data.keys() - set(FIELDS):
        raise ValueError("Invalid client settings.")
    values = defaults | data
    host = values["host"]
    if not isinstance(host, str) or not host.strip() or len(host) > 253 or any(c.isspace() for c in host.strip()):
        raise ValueError("Enter a server hostname or IP address.")
    values["host"] = host.strip()
    device = values["device_id"]
    if not isinstance(device, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", device):
        raise ValueError("Use 1–64 letters, numbers, dots, hyphens or underscores for the device ID.")
    for key, low, high in (("port", 1, 65535), ("rank", 2, 16), ("steps", 1, 64)):
        value = values[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key.capitalize()} must be an integer between {low} and {high}.")
    if values["rank"] not in (2, 4, 8, 16):
        raise ValueError("Rank must be 2, 4, 8 or 16.")
    for key in ("train_file", "llama_bundle"):
        if not isinstance(values[key], str) or "\0" in values[key]:
            raise ValueError("Enter paths on the device running this client.")
        values[key] = values[key].strip()
    if values["llama_bundle"] and not values["train_file"]:
        raise ValueError("A LLaMA bundle requires a local training shard.")
    return values


class ClientControl:
    def __init__(self, args: Namespace, run):
        self.args, self.run = args, run
        self.settings = {key: getattr(args, key) for key in FIELDS}
        self.settings.update({key: str(self.settings[key] or "") for key in ("train_file", "llama_bundle")})
        self.lock = Lock()
        self.stop_event = None
        self.thread = None
        self.events = deque(maxlen=80)
        self.state = {"status": "idle", "progress": None, "uploads": 0, "model": None, "error": None}

    def snapshot(self) -> dict:
        with self.lock:
            return self.state | {"settings": self.settings, "events": list(self.events)}

    def _append(self, event: dict) -> None:
        self.events.append({"at": time(), **event})

    def record(self, event: dict) -> None:
        with self.lock:
            self._append(event)
            kind = event["event"]
            if kind == "progress":
                self.state["progress"] = event
                self.state["error"] = None
            elif kind == "connected":
                self.state["model"] = event["model"]
            elif kind == "upload" and event["server"] == "ack":
                self.state["uploads"] += 1
            elif kind == "client-error":
                self.state["error"] = event["reason"]
            if self.state["status"] == "stopping":
                return
            match kind:
                case "connected":
                    self.state["status"] = "loading"
                case "ready" | "upload" | "client-error" | "dropped":
                    self.state["status"] = "waiting"
                case "progress":
                    self.state["status"] = "uploading" if event["step"] == event["steps"] else "training"

    def start(self, payload: dict) -> None:
        with self.lock:
            if self.stop_event is not None:
                raise RuntimeError("A client run is already active.")
            settings = settings_from(self.settings, payload)
            options = vars(self.args) | settings
            for key in ("train_file", "llama_bundle"):
                try:
                    options[key] = Path(options[key]).expanduser() if options[key] else None
                except RuntimeError as error:
                    raise ValueError(f"Could not expand {key.replace('_', ' ')}: {error}") from error
            self.settings = settings
            self.events.clear()
            self.state = {"status": "connecting", "progress": None, "uploads": 0, "model": None, "error": None}
            stop = Event()
            self.stop_event = stop
            self._append({"event": "start", "host": options["host"], "port": options["port"]})
            self.thread = Thread(target=self._work, args=(Namespace(**options), stop), daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.stop_event = None
                self.state["status"] = "failed"
                raise

    def _work(self, args: Namespace, stop: Event) -> None:
        error = None
        try:
            self.run(args, emit=self.record, stop=stop)
        except ClientStopped:
            status = "stopped"
        except Exception as exc:
            status, error = "failed", str(exc) or type(exc).__name__
        else:
            status = "completed"
        with self.lock:
            self.state["status"] = status
            if error is not None:
                self.state["error"] = error
            self._append({"event": status, "reason": error})
            self.stop_event = None

    def stop(self) -> None:
        with self.lock:
            if self.stop_event is not None and not self.stop_event.is_set():
                self.state["status"] = "stopping"
                self._append({"event": "stopping"})
                self.stop_event.set()


def handler_for(control: ClientControl):
    assets = {
        "/": ((UI / "index.html").read_bytes(), "text/html; charset=utf-8"),
        "/styles.css": ((UI / "styles.css").read_bytes(), "text/css; charset=utf-8"),
        "/app.js": ((UI / "app.js").read_bytes(), "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, body: dict, status: int = 200) -> None:
            self._send(json.dumps(body).encode(), "application/json", status)

        def _local(self) -> bool:
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                hosts.update(("127.0.0.1", "localhost"))
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            if host in hosts and (origin is None or origin == f"http://{host}"):
                return True
            self._json({"error": "Open the client UI from its local address."}, HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self):
            if not self._local():
                return
            if self.path == "/api/client":
                self._json(control.snapshot())
            elif self.path in assets:
                self._send(*assets[self.path])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if not self._local():
                return
            if self.path not in ("/api/start", "/api/stop"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 16_384:
                    raise ValueError("Send a JSON request up to 16 KiB.")
                self.connection.settimeout(5)
                payload = json.loads(self.rfile.read(length))
                if self.path == "/api/start":
                    control.start(payload)
                elif payload == {}:
                    control.stop()
                else:
                    raise ValueError("Stop expects an empty JSON object.")
            except (ValueError, OSError) as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as error:
                self._json({"error": str(error)}, HTTPStatus.CONFLICT)
            else:
                self._json(control.snapshot(), HTTPStatus.ACCEPTED)

    return Handler


def serve_ui(args: Namespace, run) -> None:
    control = ClientControl(args, run)
    with ThreadingHTTPServer(("127.0.0.1", args.ui_port), handler_for(control)) as server:
        print(f"Client UI: http://127.0.0.1:{server.server_address[1]}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            control.stop()
            if control.thread is not None:
                control.thread.join(timeout=5)
