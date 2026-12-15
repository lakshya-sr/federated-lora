"""Run the training console with a prefilled remote TCP server port."""

import argparse
from pathlib import Path

from .dashboard import RunManager, find_command, serve_dashboard
from .local_cache import use_prepared_hf_cache


def _optional_command(name: str) -> str | None:
    try:
        return find_command(name)
    except RuntimeError:
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="fixed TCP port for the training server")
    parser.add_argument("--dashboard-port", type=int, default=8765, help="local dashboard HTTP port")
    parser.add_argument("--app-dir", type=Path, default=Path("scripts"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dashboard"))
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 1 <= args.dashboard_port <= 65535:
        parser.error("--dashboard-port must be between 1 and 65535")
    app = args.app_dir.resolve()
    if not (app / "pyproject.toml").is_file():
        parser.error("Run from the repository root or point --app-dir to the Flower app.")

    cache = use_prepared_hf_cache(app.parent)
    flwr = _optional_command("flwr")
    superlink = _optional_command("flower-superlink")
    manager = RunManager(
        app, args.output.resolve(), flwr, superlink,
        tcp_defaults={"mode": "remote", "port": args.port},
    )
    if flwr is None or superlink is None:
        print("Flower runtime not found; the TCP server view is still available.", flush=True)
    print(
        f"TCP port {args.port} is prefilled. Open the TCP server view at "
        f"http://127.0.0.1:{args.dashboard_port}/#local-tcp",
        flush=True,
    )
    serve_dashboard(manager, args.dashboard_port, cache)


if __name__ == "__main__":
    main()
