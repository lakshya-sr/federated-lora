"""Host a federated LoRA run over TCP on one or several machines."""

import argparse
import hmac
import json
import os
import re
import socketserver
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from pathlib import Path
from threading import Condition, Lock, Thread
from time import monotonic, sleep
from uuid import uuid4

from ..adapters import Adapter, a_digest
from ..backends import Backend, get_backend
from ..aggregation import FEDERATED_METHODS, FIXED_RANK_METHODS, METHODS
from ..checkpoint import ModelConfig, save_checkpoint
from ..demos.llama import MODEL as LLAMA_MODEL
from ..influence import BackgroundDiagnostics
from ..live import Arrival, LiveSettings, Pending, run_buffered
from ..local_cache import use_prepared_hf_cache
from ..profiles import CLIENT_PRECISIONS, Profile
from ..simulation import DemoRunConfig, Job, RunConfig, SaveFinal, TrainingResult, simulate
from ..telemetry import EventSink, startup_stage
from .data import read_local_examples
from .protocol import (
    TOKEN_ENV, WIRE_VERSION, Packet, integer, pack_adapter, read_packet, send_packet, unpack_adapter,
)


IDENTITY = re.compile(r"[a-zA-Z0-9_.-]{1,64}")
SESSION = re.compile(r"[a-f0-9]{32}")
RANKS = (2, 4, 8, 16)
SOCKET_MODELS = ("fixture", "gpt-neo", "tinystories", LLAMA_MODEL)


@dataclass
class Ticket:
    key: str
    job: Job
    expires: float


@dataclass
class Peer:
    name: str
    session: str
    profile: Profile
    ticket: Ticket | None = None
    left: bool = False
    last_seen: float = field(default_factory=monotonic)


def job_packet(ticket: Ticket) -> Packet:
    job = ticket.job
    fields = {
        "kind": "job", "job": ticket.key, "profile": asdict(job.profile),
        "attempt": job.tick, "version": job.version, "method": job.method,
    }
    if METHODS[job.method].reset_local:
        return Packet(fields, pack_adapter(job.backbone_delta) if job.backbone_delta is not None else {})
    only_b = METHODS[job.method].shared_basis
    if only_b:
        fields["shared_a"] = a_digest(job.initial)
    return Packet(fields, pack_adapter(job.initial, only_b=only_b))


class Mailbox:
    """Assign at most one outstanding job to each registered device."""

    def __init__(
        self, options: dict, config: RunConfig, settings: LiveSettings, maximum: int, emit: EventSink,
        *, requires_local_data: bool = False, supported_precisions: tuple[str, ...] = CLIENT_PRECISIONS,
    ):
        self.options, self.config, self.settings = options, config, settings
        self.maximum, self.emit = maximum, emit
        self.requires_local_data = requires_local_data
        self.supported_precisions = supported_precisions
        self.condition = Condition()
        self.peers: dict[str, Peer] = {}
        self.by_id: dict[int, Peer] = {}
        self.arrivals: dict[str, Arrival] = {}
        self.sealed = False
        self.final: dict | None = None

    def _register(self, fields: dict, name: str, session: str) -> Packet:
        previous = self.peers.get(name)
        if previous:
            if not hmac.compare_digest(previous.session, session):
                raise ValueError(f"device ID {name} already belongs to a client in this run")
            previous.last_seen = monotonic()
            return Packet({"kind": "registered", "options": self.options, "profile": asdict(previous.profile)})
        if self.sealed:
            raise ValueError("training has begun and registration is closed for this run")
        if len(self.peers) >= self.maximum:
            raise ValueError("the server has reached its configured client limit")
        if fields.get("has_shard") is not self.requires_local_data:
            requirement = "requires" if self.requires_local_data else "does not accept"
            raise ValueError(f"this workload {requirement} a local training file")
        rank = integer(fields, "rank", min(RANKS), max(RANKS))
        if rank not in RANKS:
            raise ValueError("rank must be 2, 4, 8, or 16")
        precision = fields.get("precision")
        if precision not in self.supported_precisions:
            raise ValueError("unsupported precision for this model")
        client_id = len(self.peers)
        profile = Profile(
            client_id, self.config.fixed_rank or rank, integer(fields, "steps", 1, 64),
            integer(fields, "examples", 1, 1_000_000), integer(fields, "delay", 0, 8), precision,
        )
        peer = Peer(name, session, profile)
        self.peers[name] = self.by_id[client_id] = peer
        self.emit({"event": "registered", "device": name, **asdict(profile)})
        self.condition.notify_all()
        return Packet({"kind": "registered", "options": self.options, "profile": asdict(profile)})

    def handle(self, packet: Packet) -> Packet:
        fields = packet.fields
        name, session = fields.get("device"), fields.get("session")
        if not isinstance(name, str) or not IDENTITY.fullmatch(name) or not isinstance(session, str) or not SESSION.fullmatch(session):
            raise ValueError("invalid device ID or session")
        kind = fields.get("kind")
        with self.condition:
            if kind == "register":
                return self._register(fields, name, session)
            peer = self.peers.get(name)
            if peer is None or not hmac.compare_digest(peer.session, session):
                raise ValueError("register this client session first")
            if self.final is not None:
                return Packet(self.final)
            peer.last_seen = monotonic()
            ticket = peer.ticket
            if kind == "poll":
                if peer.left:
                    return Packet({"kind": "done"})
                if ticket is not None and monotonic() < ticket.expires:
                    return job_packet(ticket)
                return Packet({"kind": "idle"})
            if kind == "leave":
                if peer.left:
                    return Packet({"kind": "ack"})
                peer.left = True
                if ticket is not None:
                    self.arrivals[ticket.key] = Arrival(ticket.key, status="disconnected", received_at=peer.last_seen)
                    peer.ticket = None
                self.emit({"event": "disconnect", "client": peer.profile.client_id, "device": name})
                self.condition.notify_all()
                return Packet({"kind": "ack"})
            if kind not in ("progress", "result", "dropped", "client-error"):
                raise ValueError("unknown client request")
            if ticket is None or fields.get("job") != ticket.key or monotonic() >= ticket.expires:
                return Packet({"kind": "ignored"})
            job = ticket.job
            identity = {
                "client": job.profile.client_id, "device": name, "attempt": job.tick,
                "dispatch_version": job.version,
            }
            if kind == "progress":
                step = integer(fields, "step", 0, job.profile.steps)
                self.emit({"event": "client-step" if step else "client-start", **identity, "step": step, "steps": job.profile.steps})
                return Packet({"kind": "ack"})
            if kind == "result":
                try:
                    shared_a = job.initial if METHODS[job.method].shared_basis else None
                    adapter = unpack_adapter(packet.arrays, shared_a=shared_a)
                    job.validate(adapter)
                    inputs = integer(fields, "input_tokens", 0, 1_000_000_000)
                    result = TrainingResult(
                        adapter, inputs, integer(fields, "supervised_tokens", 0, inputs),
                        integer(fields, "frozen_parameter_bytes", 0, 1_000_000_000),
                    )
                except ValueError as error:
                    arrival = Arrival(ticket.key, status="invalid", reason=str(error))
                else:
                    self.emit({"event": "client-upload", **identity, "bytes": job.upload_bytes(adapter)})
                    arrival = Arrival(ticket.key, result)
            else:
                reason = fields.get("message")
                arrival = Arrival(ticket.key, status=kind, reason=reason[:250] if isinstance(reason, str) else "")
            self.arrivals[ticket.key] = replace(arrival, received_at=peer.last_seen)
            peer.ticket = None
            self.condition.notify_all()
            return Packet({"kind": "ack"})

    def roster(self, minimum: int, timeout: float, window: float) -> dict[int, Profile]:
        deadline = monotonic() + timeout
        ready_at = None
        with self.condition:
            while True:
                now = monotonic()
                active = {key: peer.profile for key, peer in self.by_id.items() if not peer.left}
                if len(active) >= minimum:
                    if ready_at is None:
                        ready_at = min(deadline, now + window)
                    if now >= ready_at or len(active) == self.maximum:
                        self.sealed = True
                        return active
                else:
                    ready_at = None
                if now >= deadline:
                    raise RuntimeError(f"only {len(active)} clients registered before the deadline, need {minimum}")
                self.condition.wait((ready_at or deadline) - now)

    def dispatch(self, tasks: Sequence[Pending]) -> list[str]:
        keys = []
        with self.condition:
            for task in tasks:
                peer = self.by_id[task.node]
                if peer.left or task.job.tick > 0 and task.sent_at - peer.last_seen >= self.settings.reply_timeout:
                    keys.append("")
                    continue
                key = uuid4().hex
                peer.ticket = Ticket(key, task.job, task.sent_at + self.settings.reply_timeout)
                keys.append(key)
        return keys

    def collect(self, pending: Mapping[str, Pending]) -> list[Arrival]:
        with self.condition:
            arrivals = [item for key, item in self.arrivals.items() if key in pending]
            self.arrivals.clear()
            return arrivals

    def train_round(self, jobs: Sequence[Job]) -> dict[int, TrainingResult]:
        now = monotonic()
        tasks = [Pending(job.profile.client_id, job, now) for job in jobs]
        pending = {}
        for task, key in zip(tasks, self.dispatch(tasks), strict=True):
            job = task.job
            if key:
                pending[key] = task
                self.emit({
                    "event": "dispatch", "client": task.client_id, "attempt": job.tick,
                    "dispatch_version": job.version, "adapter_download_bytes": job.download_bytes(),
                })
            else:
                self.emit({"event": "result", "client": task.client_id, "attempt": job.tick, "status": "disconnected"})
        trained = {}
        while pending:
            with self.condition:
                arrived = [self.arrivals.pop(key) for key in pending if key in self.arrivals]
                left = now + self.settings.reply_timeout - monotonic()
                if not arrived and left > 0:
                    self.condition.wait(left)
                    continue
            for arrival in arrived:
                task = pending.pop(arrival.message_id)
                if arrival.result is not None:
                    trained[task.client_id] = arrival.result
                self.emit({
                    "event": "result", "client": task.client_id, "attempt": task.job.tick,
                    "status": "received" if arrival.result is not None else arrival.status,
                })
            if left <= 0:
                for task in pending.values():
                    self.emit({"event": "result", "client": task.client_id, "attempt": task.job.tick, "status": "timed-out"})
                break
        return trained

    def finish(self, error: str | None = None) -> None:
        with self.condition:
            self.final = {"kind": "done", "error": error}


class TCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], mailbox: Mailbox, token: str):
        self.mailbox = mailbox
        self.token = token.encode()
        super().__init__(address, TCPHandler)


class TCPHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(5)
        try:
            request = read_packet(self.request)
            supplied = request.fields.get("token")
            if request.fields.get("wire") != WIRE_VERSION:
                raise ValueError("incompatible federated LoRA wire version")
            if not isinstance(supplied, str) or not hmac.compare_digest(supplied.encode(), self.server.token):
                raise ValueError(f"client and server need the same {TOKEN_ENV}")
            response = self.server.mailbox.handle(request)
        except (ValueError, OverflowError) as error:
            response = Packet({"kind": "error", "message": str(error)})
        except (EOFError, OSError):
            return
        try:
            send_packet(self.request, response)
        except OSError:
            pass


@dataclass(frozen=True)
class Network:
    address: tuple[str, int] = ("127.0.0.1", 5100)
    min_clients: int = 2
    max_clients: int = 128
    join_timeout: float = 60
    join_window: float = 2
    shutdown_grace: float = 2

    def __post_init__(self) -> None:
        if not 1 <= self.min_clients <= self.max_clients:
            raise ValueError("min-clients must be positive and at most max-clients")
        timers = (self.join_timeout, self.join_window, self.shutdown_grace)
        if not all(isfinite(value) and value >= 0 for value in timers):
            raise ValueError("join and shutdown timers must be finite and nonnegative")


def serve(
    network: Network, config: RunConfig, settings: LiveSettings, *,
    client_options: dict, load_backend: Callable[[], Backend], emit: EventSink,
    save_final: SaveFinal | None = None, save_commit: SaveFinal | None = None, measure: bool = False, token: str = "",
    requires_local_data: bool = False, supported_precisions: tuple[str, ...] = CLIENT_PRECISIONS,
    evaluate_on_commit: bool = False, defer_diagnostics: bool = False,
) -> None:
    """Coordinate clients for any task that supplies a LoRA backend."""
    mailbox = Mailbox(
        client_options, config, settings, network.max_clients, emit,
        requires_local_data=requires_local_data, supported_precisions=supported_precisions,
    )
    with TCPServer(network.address, mailbox, token) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        emit({"event": "listening", "host": server.server_address[0], "port": server.server_address[1]})
        try:
            profiles = mailbox.roster(network.min_clients, network.join_timeout, network.join_window)
            emit({
                "event": "roster", "profiles": [
                    {"device": mailbox.by_id[key].name, **asdict(profile)} for key, profile in profiles.items()
                ],
            })
            backend = load_backend()
            initial, evaluate = backend.initial_adapter(config.global_rank), backend.evaluate

            background = BackgroundDiagnostics(emit, (p.client_id for p in profiles.values())) if defer_diagnostics else nullcontext()
            with background as diagnostics:
                if config.synchronous:
                    rows = simulate(
                        config, initial, mailbox.train_round, evaluate, profiles=tuple(profiles.values()),
                        emit=emit, measure=measure, save_final=save_final, save_commit=save_commit,
                        checkpoint_each_tick=evaluate_on_commit,
                        diagnostics=diagnostics,
                    )
                else:
                    rows = run_buffered(
                        config, settings, profiles, initial, evaluate, dispatch=mailbox.dispatch,
                        collect=mailbox.collect, measure=measure, emit=emit, save_final=save_final, save_commit=save_commit,
                        evaluate_on_commit=evaluate_on_commit, diagnostics=diagnostics,
                    )
                for row in rows:
                    emit(row if "event" in row else {"event": "initial" if row["tick"] == -1 else "tick", **row})
            if config.synchronous:
                emit({"event": "final", "version": row["version"]})
            mailbox.finish()
            sleep(network.shutdown_grace)
        except (Exception, KeyboardInterrupt) as error:
            mailbox.finish(str(error))
            if not isinstance(error, KeyboardInterrupt):
                sleep(min(network.shutdown_grace, 1.0))
            raise
        finally:
            server.shutdown()
            worker.join()


def run(args: argparse.Namespace) -> None:
    llama = args.model == LLAMA_MODEL
    tinystories = args.model == "tinystories" or llama
    config_type = DemoRunConfig if tinystories else RunConfig
    config = config_type(
        seed=args.seed, ticks=args.ticks, method=args.method, outages="none", dropout_rate=0,
        global_rank=8 if args.method in FIXED_RANK_METHODS else 16, buffer_size=args.buffer_size,
        max_age=args.max_staleness, example_cap=args.example_cap, clip_norm=args.clip_norm,
        staleness_power=args.staleness_power,
    )
    settings = LiveSettings(args.reply_timeout, args.buffer_wait)
    output = args.events
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
    event_lock = Lock()

    def emit(event):
        line = json.dumps(event, allow_nan=False, sort_keys=True)
        with event_lock:
            print(line, flush=True)
            if output:
                with output.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")

    options = {"model": args.model, "seed": args.seed, "max_length": args.max_length, "learning_rate": args.learning_rate}

    def load_backend() -> Backend:
        if llama:
            from ..demos.llama.backend import LlamaTrainer

            return LlamaTrainer(
                args.llama_bundle, args.seed, read_local_examples(args.validation_file, validation=True),
                args.max_length, args.eval_max_examples, args.learning_rate,
            ).backend()
        if args.model != "tinystories":
            return get_backend(args.model, args.seed)
        with startup_stage("tcp-server", "model-import"):
            from ..demos.tinystories import TinyStoriesDemo

        trainer = TinyStoriesDemo(
            args.model, args.seed, read_local_examples(args.validation_file, validation=True),
            args.max_length, args.eval_max_examples, args.learning_rate, profile_role="tcp-server",
        )
        return Backend(trainer.initial_adapter, trainer.train, trainer.evaluate)

    def save_final(version: int, adapter: Adapter) -> None:
        if version and args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(args.checkpoint, ModelConfig(
                args.model, args.seed, args.max_length, args.method, version, dolly=True,
            ), adapter)
            emit({"event": "checkpoint", "version": version, "path": str(args.checkpoint)})

    publisher = nullcontext()
    if llama:
        from ..demos.llama.export import open_publisher

        publisher = open_publisher(args.llama_source, args.llama_bundle, args.llama_adapters, args.llama_cpp)
        options["base_sha256"] = publisher.base

    with publisher as artifacts:
        serve(
            Network((args.listen, args.port), args.min_clients, args.max_clients, args.join_timeout,
                    args.join_window, args.shutdown_grace),
            config, settings, client_options=options, load_backend=load_backend, emit=emit,
            save_final=save_final if args.checkpoint else None,
            save_commit=artifacts.submit if artifacts is not None else None, measure=args.measure,
            token=os.environ.get(TOKEN_ENV, ""), requires_local_data=tinystories,
            supported_precisions=("fp32",) if llama or args.model == "fixture" else CLIENT_PRECISIONS,
            defer_diagnostics=tinystories,
        )


def main() -> None:
    use_prepared_hf_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5100)
    parser.add_argument("--min-clients", type=int, default=2)
    parser.add_argument("--max-clients", type=int, default=128)
    parser.add_argument("--join-timeout", type=float, default=60)
    parser.add_argument("--join-window", type=float, default=2, help="collect more devices after reaching the minimum")
    parser.add_argument("--reply-timeout", type=float, default=120)
    parser.add_argument("--shutdown-grace", type=float, default=2)
    parser.add_argument("--model", choices=SOCKET_MODELS, default="fixture")
    parser.add_argument("--validation-file", type=Path)
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--llama-bundle", type=Path)
    parser.add_argument("--llama-adapters", type=Path)
    parser.add_argument("--llama-cpp", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--events", type=Path, help="append JSON lines to this file as well as stdout")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ticks", type=int, default=4)
    parser.add_argument("--method", choices=FEDERATED_METHODS, default="compact")
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--eval-max-examples", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--buffer-size", type=int, default=3)
    parser.add_argument("--buffer-wait", type=float, default=0.75)
    parser.add_argument("--max-staleness", type=int, default=2)
    parser.add_argument("--example-cap", type=int, default=25)
    parser.add_argument("--clip-norm", type=float, default=1)
    parser.add_argument("--staleness-power", type=float, default=1)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if (args.model in ("tinystories", LLAMA_MODEL)) != (args.validation_file is not None):
        parser.error("tinystories and stories-llama require --validation-file")
    if args.checkpoint and args.model != "tinystories":
        parser.error("--checkpoint requires --model tinystories, use --llama-adapters for stories-llama")
    llama_paths = (args.llama_source, args.llama_bundle, args.llama_adapters, args.llama_cpp)
    if args.model == LLAMA_MODEL and not all(llama_paths[:3]):
        parser.error("stories-llama requires --llama-source, --llama-bundle, and --llama-adapters")
    if args.model != LLAMA_MODEL and any(llama_paths):
        parser.error("LLaMA artifact paths require --model stories-llama")
    if not 16 <= args.max_length <= 2048 or not isfinite(args.learning_rate) or args.learning_rate <= 0 or args.eval_max_examples < 0:
        parser.error("invalid sequence length, learning rate, or evaluation budget")
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        parser.exit(1, f"Server: {error}\n")


if __name__ == "__main__":
    main()
