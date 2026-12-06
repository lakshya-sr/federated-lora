"""Shared HTTP routes for the dashboard Chat view and standalone inference."""

import json
import logging
from collections import deque
from contextlib import closing
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

from .engine import available_models, generate, logger as chat_logger, missing_training_packages, parse_chat


CHAT_LOG = "chat.log"
UI = Path(__file__).with_name("ui")


def chat_assets(index: Path, styles: Path) -> dict:
    markup = index.read_bytes().replace(b"<!-- CHAT_PANEL -->", (UI / "chat_panel.html").read_bytes())
    return {
        "/": (markup, "text/html; charset=utf-8"),
        "/styles.css": (styles.read_bytes(), "text/css; charset=utf-8"),
        "/common.js": ((UI / "common.js").read_bytes(), "text/javascript; charset=utf-8"),
        "/chat.js": ((UI / "chat.js").read_bytes(), "text/javascript; charset=utf-8"),
    }


class InferenceHandler(BaseHTTPRequestHandler):
    model_output: Path
    checkpoints: tuple[Path, ...] = ()
    log_dir: Path
    generation: Lock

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

    def read_json(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Send an application/json request.")
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 16_384:
            raise ValueError("Invalid request length.")
        return json.loads(self.rfile.read(length))

    def inference_get(self, path: str) -> bool:
        log = self.log_dir / CHAT_LOG
        if path == "/api/chat/models":
            missing = missing_training_packages()
            models = [model.describe() for model in available_models(self.model_output, self.checkpoints)]
            chat_logger.info(
                "catalog loaded models=%d checkpoints=%d missing=%s",
                len(models), sum(bool(model["run_id"]) for model in models), ",".join(missing) or "none",
            )
            self.send_json({"ready": not missing, "missing": missing, "models": models})
        elif path == "/api/chat/logs":
            self.send_json({"lines": list(deque(self.chat_log_lines(log), maxlen=350))})
        elif path == "/api/export/chat":
            self.send_data("".join(self.chat_log_lines(log)).encode(), "text/plain; charset=utf-8", filename=CHAT_LOG)
        else:
            return False
        return True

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
            source = next((model for model in available_models(self.model_output, self.checkpoints) if model.id == chat.model), None)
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
        if not self.generation.acquire(timeout=3):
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
            self.generation.release()


def configure_chat_logging(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(output / CHAT_LOG, maxBytes=512_000, backupCount=2, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    chat_logger.setLevel(logging.INFO)
    chat_logger.propagate = False
    for target in (handler, logging.StreamHandler()):
        target.setFormatter(formatter)
        chat_logger.addHandler(target)
