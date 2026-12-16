"""Join a federated TCP server and train on this device's local data."""

import argparse
import base64
import binascii
import json
import random
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

from ..backends import Backend, get_backend
from ..profiles import CLIENT_PRECISIONS, Profile
from ..demos.llama import MODEL as LLAMA_MODEL
from ..local_cache import use_prepared_hf_cache
from ..telemetry import EventSink, startup_stage
from ..aggregation import METHODS
from .data import read_local_examples, read_local_examples_bytes
from .protocol import Packet, RequestError, pack_adapter, socket_request, unpack_adapter
from .training import ClientStopped, local_job


def session_id(path: Path | None) -> str:
    if path is None:
        return uuid4().hex
    value = uuid4().hex
    try:
        with path.open("x", encoding="ascii") as stream:
            stream.write(value + "\n")
    except FileExistsError:
        value = path.read_text(encoding="ascii").strip()
    return value


DATA_MODELS = {"tinystories", LLAMA_MODEL}


def _request_with_retry(
    address: tuple[str, int], fields: dict, *, reconnect_timeout: float, poll_interval: float,
    stop: Event | None,
) -> Packet:
    deadline = monotonic() + reconnect_timeout
    while True:
        if stop is not None and stop.is_set():
            raise ClientStopped
        try:
            return socket_request(address, Packet(fields), timeout=5)
        except (OSError, EOFError):
            if monotonic() >= deadline:
                raise
            if stop is not None:
                if stop.wait(poll_interval):
                    raise ClientStopped
            else:
                sleep(poll_interval)


def fetch_server_dataset(
    address: tuple[str, int], device: str, session: str, *, reconnect_timeout: float, poll_interval: float,
    stop: Event | None = None,
):
    """Ask the server for options and, for data workloads without a local file, a training shard."""
    hello = _request_with_retry(
        address, {"kind": "hello"}, reconnect_timeout=reconnect_timeout, poll_interval=poll_interval, stop=stop,
    ).fields
    options = hello.get("options")
    if not isinstance(options, dict):
        raise RequestError("the server did not return its training options")
    if options.get("model") not in DATA_MODELS:
        return options, None
    if not hello.get("dataset"):
        raise RequestError("the server has no training shards; pass --train-file or set --dataset-dir on the server")
    started = _request_with_retry(
        address, {"kind": "dataset-start", "device": device, "session": session},
        reconnect_timeout=reconnect_timeout, poll_interval=poll_interval, stop=stop,
    ).fields
    shard, size = started.get("shard"), started.get("bytes")
    if not isinstance(shard, str) or type(size) is not int or size < 1:
        raise RequestError("the server returned an invalid dataset assignment")
    chunks = []
    offset = 0
    while offset < size:
        reply = _request_with_retry(
            address,
            {"kind": "dataset-chunk", "device": device, "session": session, "shard": shard, "offset": offset},
            reconnect_timeout=reconnect_timeout, poll_interval=poll_interval, stop=stop,
        ).fields
        encoded, next_offset = reply.get("data"), reply.get("next")
        if not isinstance(encoded, str) or type(next_offset) is not int:
            raise RequestError("the server returned an invalid dataset chunk")
        try:
            chunk = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise RequestError("the server returned invalid dataset bytes") from error
        if next_offset <= offset or next_offset > size or len(chunk) != next_offset - offset:
            raise RequestError("the server returned an unexpected dataset chunk length")
        chunks.append(chunk)
        offset = next_offset
    return options, read_local_examples_bytes(b"".join(chunks), source=f"server shard {shard}")


@dataclass(frozen=True)
class Worker:
    address: tuple[str, int]
    device_id: str
    session: str
    rank: int = 8
    steps: int = 4
    precision: str = "fp32"
    delay_profile: int = 0
    seed: int = 17
    reconnect_timeout: float = 30
    poll_interval: float = 0.15
    reply_delay: float = 0
    dropout_rate: float = 0
    leave_after: int | None = None


def fit(
    settings: Worker, load_backend: Callable[[dict], Backend], *, examples: int, has_local_data: bool = False,
    emit: EventSink | None = None, stop: Event | None = None,
) -> None:
    """Train using the caller's local backend for each dispatched task."""
    identity = {"device": settings.device_id, "session": settings.session}
    address = settings.address
    rng = random.Random(settings.seed)

    def publish(event: dict) -> None:
        if emit is None:
            print(json.dumps(event), flush=True)
        else:
            emit(event)

    def check_stop() -> None:
        if stop is not None and stop.is_set():
            raise ClientStopped

    def pause(seconds: float) -> None:
        if stop is None:
            sleep(seconds)
        elif stop.wait(seconds):
            raise ClientStopped

    def exchange(kind: str, *, arrays=None, retry=True, **fields) -> Packet:
        packet = Packet({"kind": kind, **identity, **fields}, arrays or {})
        deadline = monotonic() + settings.reconnect_timeout
        while True:
            if kind != "leave":
                check_stop()
            try:
                return socket_request(address, packet, timeout=5 if retry else 1)
            except (OSError, EOFError):
                if not retry or monotonic() >= deadline:
                    raise
                pause(settings.poll_interval)

    registered = exchange(
        "register", rank=settings.rank, steps=settings.steps, examples=examples,
        precision=settings.precision, delay=settings.delay_profile, has_shard=has_local_data,
    ).fields
    completed = 0
    try:
        check_stop()
        options = registered["options"]
        seed = options["seed"]
        profile = Profile(**registered["profile"])
        if profile.examples != examples:
            raise RequestError("the local example count changed after this device registered")
        connected = {"event": "connected", "device": settings.device_id, **registered["profile"]}
        if emit is not None:
            connected["model"] = options["model"]
        publish(connected)
        backend = load_backend(options)
        if emit is not None:
            emit({"event": "ready"})

        while True:
            packet = exchange("poll")
            kind = packet.fields["kind"]
            if kind == "done":
                if packet.fields.get("error"):
                    raise RequestError(packet.fields["error"])
                break
            if kind == "idle":
                pause(settings.poll_interval)
                continue
            if kind != "job":
                raise RequestError(f"unexpected reply kind {kind}")
            fields = packet.fields
            if fields.get("profile") != registered["profile"]:
                raise RequestError("job profile does not match the registered device")
            key = fields["job"]
            tick, version, method = fields["attempt"], fields["version"], fields["method"]

            def progress(step: int) -> None:
                check_stop()
                if emit is not None:
                    emit({"event": "progress", "attempt": tick, "version": version,
                          "step": step, "steps": profile.steps})
                try:
                    exchange("progress", job=key, step=step, retry=False)
                except (OSError, EOFError):
                    # Progress can be lost during a reconnect. Retain the trained adapter.
                    pass

            try:
                progress(0)
                rule = METHODS[method]
                backbone = unpack_adapter(packet.arrays) if rule.reset_local and packet.arrays else None
                job = local_job(
                    backend, profile, tick, version, method, seed,
                    decode=lambda basis: unpack_adapter(packet.arrays, shared_a=basis),
                    backbone=backbone, shared_digest=fields.get("shared_a"),
                )
                with startup_stage("tcp-client", "training"):
                    result = backend.train(job, progress=progress)
                job.validate(result.adapter)
            except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
                reply = exchange("client-error", job=key, message=str(error))
                publish({"event": "client-error", "attempt": tick, "reason": str(error)})
            else:
                if settings.reply_delay:
                    pause(settings.reply_delay)
                if rng.random() < settings.dropout_rate:
                    reply = exchange("dropped", job=key)
                    publish({"event": "dropped", "attempt": tick})
                else:
                    reply = exchange(
                        "result", job=key, arrays=pack_adapter(result.adapter, only_b=rule.shared_basis),
                        input_tokens=result.input_tokens, supervised_tokens=result.supervised_tokens,
                        frozen_parameter_bytes=result.frozen_parameter_bytes,
                    )
                    publish({
                        "event": "upload", "attempt": tick, "version": version,
                        "bytes": job.upload_bytes(result.adapter), "server": reply.fields["kind"],
                    })
            completed += 1
            if reply.fields["kind"] == "done":
                if reply.fields.get("error"):
                    raise RequestError(reply.fields["error"])
                break
            if settings.leave_after is not None and completed >= settings.leave_after:
                exchange("leave", retry=False)
                break
    except (ClientStopped, KeyboardInterrupt, OSError, EOFError, RuntimeError, ValueError, ImportError, KeyError):
        try:
            exchange("leave", retry=False)
        except (OSError, EOFError, RequestError):
            pass
        raise


def run(args: argparse.Namespace, *, emit: EventSink | None = None, stop: Event | None = None) -> None:
    session = session_id(args.session_file)
    data = read_local_examples(args.train_file) if args.train_file else None
    if data is None:
        _, data = fetch_server_dataset(
            (args.host, args.port), args.device_id, session,
            reconnect_timeout=args.reconnect_timeout, poll_interval=args.poll_interval, stop=stop,
        )

    def load_backend(options: dict) -> Backend:
        seed = options["seed"]
        if options["model"] == LLAMA_MODEL:
            from ..demos.llama.backend import LlamaTrainer

            if args.llama_bundle is None or data is None:
                raise ValueError("stories-llama requires --llama-bundle and --train-file")
            base = json.loads((args.llama_bundle / "base.json").read_text(encoding="utf-8"))
            if base["weights_sha256"] != options["base_sha256"]:
                raise ValueError("local LLaMA bundle differs from the server base")
            return LlamaTrainer(
                args.llama_bundle, seed, data, options["max_length"], 0, options["learning_rate"],
            ).backend(local_shard=True)
        if data is None:
            return get_backend(options["model"], seed)
        with startup_stage("tcp-client", "model-import"):
            from ..demos.tinystories import TinyStoriesDemo

        trainer = TinyStoriesDemo(
            options["model"], seed, data, options["max_length"], learning_rate=options["learning_rate"],
            profile_role="tcp-client",
        )
        return Backend(
            trainer.initial_adapter, partial(trainer.train, training_indices=tuple(range(len(data.rows)))),
            trainer.evaluate,
        )

    fit(
        Worker(
            address=(args.host, args.port), device_id=args.device_id, session=session,
            rank=args.rank, steps=args.steps, precision=args.precision, delay_profile=args.delay_profile,
            seed=args.seed, reconnect_timeout=args.reconnect_timeout, poll_interval=args.poll_interval,
            reply_delay=args.reply_delay, dropout_rate=args.dropout_rate, leave_after=args.leave_after,
        ),
        load_backend, examples=len(data.rows) if data else args.examples, has_local_data=data is not None,
        emit=emit, stop=stop,
    )

def main() -> None:
    use_prepared_hf_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5100)
    parser.add_argument("--id", dest="device_id", default=socket.gethostname())
    parser.add_argument("--session-file", type=Path, help="retain a device session across a client restart")
    parser.add_argument("--llama-bundle", type=Path, help="local pretrained stories-llama bundle")
    parser.add_argument("--train-file", type=Path, help="local Dolly-format JSONL; omit it to request a training shard from the server")
    parser.add_argument("--examples", type=int, default=20, help="number of local examples for synthetic models")
    parser.add_argument("--rank", type=int, choices=(2, 4, 8, 16), default=8)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--precision", choices=CLIENT_PRECISIONS, default="fp32")
    parser.add_argument("--delay-profile", type=int, default=0)
    parser.add_argument("--reply-delay", type=float, default=0, help="seconds to wait before uploading")
    parser.add_argument("--dropout-rate", type=float, default=0, help="probability of omitting any local update")
    parser.add_argument("--leave-after", type=int, help="leave explicitly after this many training jobs")
    parser.add_argument("--seed", type=int, default=17, help="seed for simulated dropouts")
    parser.add_argument("--reconnect-timeout", type=float, default=30)
    parser.add_argument("--poll-interval", type=float, default=0.15)
    parser.add_argument("--web-ui", action="store_true", help="serve a local web UI for this client")
    parser.add_argument("--ui-port", type=int, default=8766, help="local web UI port (default: 8766)")
    args = parser.parse_args()
    if args.web_ui and not 0 <= args.ui_port <= 65535:
        parser.error("--ui-port must be between 0 and 65535")
    if not 0 <= args.dropout_rate <= 1:
        parser.error("dropout-rate must be between 0 and 1")
    if args.leave_after is not None and args.leave_after < 1:
        parser.error("leave-after must be at least 1")
    if not all(isfinite(value) and value >= 0 for value in (args.reply_delay, args.reconnect_timeout, args.poll_interval)) or args.poll_interval == 0:
        parser.error("timers must be finite and nonnegative, with a positive poll interval")
    try:
        if args.web_ui:
            from .client_web import serve_ui

            serve_ui(args, run)
        else:
            run(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, EOFError, RuntimeError, ValueError, ImportError) as error:
        parser.exit(1, f"Client {args.device_id}: {error}\n")


if __name__ == "__main__":
    main()
