"""Join a federated TCP server and train on this device's local data."""

import argparse
import json
import random
import socket
import sys
from functools import partial
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from .adapters import a_digest
from .backends import Backend, get_backend
from .baselines import fresh_adapter
from .profiles import CLIENT_PRECISIONS, Profile
from .simulation import Job
from .socket_data import read_local_examples
from .socket_wire import Packet, RequestError, pack_adapter, socket_request, unpack_adapter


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


def run(args: argparse.Namespace) -> None:
    data = read_local_examples(args.train_file) if args.train_file else None
    identity = {"device": args.device_id, "session": session_id(args.session_file)}
    address = (args.host, args.port)
    rng = random.Random(args.seed)

    def exchange(kind: str, *, arrays=None, retry=True, **fields) -> Packet:
        packet = Packet({"kind": kind, **identity, **fields}, arrays or {})
        deadline = monotonic() + args.reconnect_timeout
        while True:
            try:
                return socket_request(address, packet, timeout=5 if retry else 1)
            except (OSError, EOFError):
                if not retry or monotonic() >= deadline:
                    raise
                sleep(args.poll_interval)

    registered = exchange(
        "register", rank=args.rank, steps=args.steps, examples=len(data.rows) if data else args.examples,
        precision=args.precision, delay=args.delay_profile, has_shard=data is not None,
    ).fields
    options = registered["options"]
    seed = options["seed"]
    profile = Profile(**registered["profile"])
    if profile.examples != (len(data.rows) if data else args.examples):
        raise RequestError("the local example count changed after this device registered")
    print(json.dumps({"event": "connected", "device": args.device_id, **registered["profile"]}), flush=True)

    if data:
        from .language_model import LanguageModel

        trainer = LanguageModel(
            options["model"], seed, data, options["max_length"], learning_rate=options["learning_rate"],
        )
        backend = Backend(
            trainer.initial_adapter, partial(trainer.train, training_indices=tuple(range(len(data.rows)))),
            trainer.evaluate,
        )
    else:
        backend = get_backend(options["model"], seed)

    completed = 0
    try:
        while True:
            packet = exchange("poll")
            kind = packet.fields["kind"]
            if kind == "done":
                if packet.fields.get("error"):
                    raise RequestError(packet.fields["error"])
                break
            if kind == "idle":
                sleep(args.poll_interval)
                continue
            if kind != "job":
                raise RequestError(f"unexpected reply kind {kind}")
            fields = packet.fields
            if fields.get("profile") != registered["profile"]:
                raise RequestError("job profile does not match the registered device")
            key = fields["job"]
            tick, version, method = fields["attempt"], fields["version"], fields["method"]

            def progress(step: int) -> None:
                try:
                    exchange("progress", job=key, step=step, retry=False)
                except (OSError, EOFError):
                    # Progress can be lost during a reconnect. Retain the trained adapter.
                    pass

            try:
                progress(0)
                shared_a = backend.initial_adapter(profile.rank) if method == "ffa-lora" else None
                backbone = None
                if method == "flora":
                    backbone = unpack_adapter(packet.arrays) if packet.arrays else None
                    template = backbone if backbone is not None else backend.initial_adapter(profile.rank)
                    initial = fresh_adapter(template, profile.rank, seed, tick, profile.client_id)
                else:
                    if shared_a is not None and a_digest(shared_a) != fields["shared_a"]:
                        raise ValueError("the local FFA-LoRA basis differs from the server basis")
                    initial = unpack_adapter(packet.arrays, shared_a=shared_a)
                job = Job(profile, tick, version, initial, method, backbone)
                result = backend.train(job, progress=progress)
                job.validate(result.adapter)
            except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
                reply = exchange("client-error", job=key, message=str(error))
                print(json.dumps({"event": "client-error", "attempt": tick, "reason": str(error)}), flush=True)
            else:
                if args.reply_delay:
                    sleep(args.reply_delay)
                if rng.random() < args.dropout_rate:
                    reply = exchange("dropped", job=key)
                    print(json.dumps({"event": "dropped", "attempt": tick}), flush=True)
                else:
                    reply = exchange(
                        "result", job=key, arrays=pack_adapter(result.adapter, only_b=method == "ffa-lora"),
                        input_tokens=result.input_tokens, supervised_tokens=result.supervised_tokens,
                        frozen_parameter_bytes=result.frozen_parameter_bytes,
                    )
                    print(json.dumps({
                        "event": "upload", "attempt": tick, "version": version,
                        "bytes": job.upload_bytes(result.adapter), "server": reply.fields["kind"],
                    }), flush=True)
            completed += 1
            if reply.fields["kind"] == "done":
                if reply.fields.get("error"):
                    raise RequestError(reply.fields["error"])
                break
            if args.leave_after is not None and completed >= args.leave_after:
                exchange("leave", retry=False)
                break
    except KeyboardInterrupt:
        try:
            exchange("leave", retry=False)
        except (OSError, EOFError, RequestError):
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5100)
    parser.add_argument("--id", dest="device_id", default=socket.gethostname())
    parser.add_argument("--session-file", type=Path, help="retain a device session across a client restart")
    parser.add_argument("--train-file", type=Path, help="local Dolly-format JSONL for TinyStories")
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
    args = parser.parse_args()
    if not 0 <= args.dropout_rate <= 1:
        parser.error("dropout-rate must be between 0 and 1")
    if args.leave_after is not None and args.leave_after < 1:
        parser.error("leave-after must be at least 1")
    if not all(isfinite(value) and value >= 0 for value in (args.reply_delay, args.reconnect_timeout, args.poll_interval)) or args.poll_interval == 0:
        parser.error("timers must be finite and nonnegative, with a positive poll interval")
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, EOFError, RuntimeError, ValueError, ImportError) as error:
        parser.exit(1, f"Client {args.device_id}: {error}\n")


if __name__ == "__main__":
    main()
