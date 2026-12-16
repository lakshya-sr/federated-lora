"""Run the training console for a selected demo with a prefilled TCP port."""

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
    parser.add_argument("--port", type=int, required=True, help="fixed TCP port prefilled for the TCP server view")
    parser.add_argument("--demo", choices=("tinystories", "massive"), default="tinystories", help="dashboard demo to open")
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
        tcp_defaults={"port": args.port}, demo=args.demo,
    )
    if flwr is None or superlink is None:
        print("Flower runtime not found; the TCP server view is still available.", flush=True)
    validation = manager.tcp_defaults.get("validation-file")
    if validation:
        print(f"Default validation JSONL: {validation}", flush=True)
    dataset = manager.tcp_defaults.get("dataset-dir")
    if dataset:
        print(f"Default dataset directory: {dataset}", flush=True)
    if args.demo == "massive":
        print(
            f"Demo: Massive. TCP port {args.port} is prefilled for the TCP server view. "
            f"Open http://127.0.0.1:{args.dashboard_port}/#massive",
            flush=True,
        )
    else:
        print(
            f"Demo: TinyStories LLaMA. TCP port {args.port} is prefilled. "
            f"Open http://127.0.0.1:{args.dashboard_port}/#local-tcp",
            flush=True,
        )
    serve_dashboard(manager, args.dashboard_port, cache)


if __name__ == "__main__":
    main()
