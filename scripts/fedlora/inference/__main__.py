"""Serve the model inference interface without starting a training process."""

import argparse
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from zipfile import BadZipFile

from ..checkpoint import read_checkpoint_config
from ..local_cache import use_prepared_hf_cache
from .http import CHAT_LOG, UI, InferenceHandler, chat_assets, chat_logger, configure_chat_logging


def main() -> None:
    use_prepared_hf_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--output", type=Path, default=Path("outputs/dashboard"), help="discover saved training runs here")
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--checkpoint", type=Path, action="append", default=[], help="include a server checkpoint from any directory")
    args = parser.parse_args()
    paths = tuple(path.resolve() for path in args.checkpoint)
    for path in paths:
        try:
            if read_checkpoint_config(path).model != "tinystories":
                raise ValueError("this interface serves full TinyStories checkpoints")
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
            parser.error(f"{path}: {error}")

    styles = Path(__file__).parents[1] / "dashboard_ui" / "styles.css"
    assets = chat_assets(UI / "index.html", styles)
    if paths:
        html, kind = assets["/"]
        assets["/"] = (html.replace(b"<body>", b'<body data-select-checkpoint="true">'), kind)
    assets["/inference.js"] = ((UI / "inference.js").read_bytes(), "text/javascript; charset=utf-8")

    class Handler(InferenceHandler):
        model_output, log_dir = args.output.resolve(), args.log_dir.resolve()
        checkpoints = paths
        generation = Lock()

        def do_GET(self):
            path = urlsplit(self.path).path
            if self.inference_get(path):
                return
            asset = assets.get(path)
            if asset is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self.send_data(*asset)

        def do_POST(self):
            if self.path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                self.stream_chat(self.read_json())
            except (ValueError, TypeError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as error:
                self.send_json({"error": str(error)}, HTTPStatus.CONFLICT)
            except OSError as error:
                self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        configure_chat_logging(Handler.log_dir)
        print(f"Model inference at http://127.0.0.1:{server.server_port}", flush=True)
        chat_logger.info("chat diagnostics log=%s", Handler.log_dir / CHAT_LOG)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
