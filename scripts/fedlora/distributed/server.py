"""Host a federated LoRA run over TCP on one or several machines."""

import argparse
import base64
import hmac
import json
import os
import re
import signal
import socketserver
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from pathlib import Path
from threading import Condition, Event, Lock, Thread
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
from ..profiles import CLIENT_PRECISIONS, Profile, precision_metadata
from ..simulation import DemoRunConfig, Job, Reply, RunConfig, SaveFinal, TrainingResult, UpdateBuffer, simulate
from ..telemetry import EventSink, startup_stage
from .data import read_local_examples
from .protocol import (
    TOKEN_ENV, WIRE_VERSION, Packet, integer, pack_adapter, read_packet, send_packet, unpack_adapter,
)


IDENTITY = re.compile(r"[a-zA-Z0-9_.-]{1,64}")
SESSION = re.compile(r"[a-f0-9]{32}")
RANKS = (2, 4, 8, 16)
SOCKET_MODELS = ("fixture", "gpt-neo", "tinystories", LLAMA_MODEL)
DATASET_CHUNK = 96 * 1024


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


@dataclass(frozen=True)
class DatasetLease:
    shard: Path
    size: int


class DatasetStore:
    """Offer prepared client shards to clients that connect without local data."""

    def __init__(self, directory: Path | None):
        self.directory = directory
        self.files = sorted(directory.glob("client-*.jsonl")) if directory is not None else []
        self.leases: dict[tuple[str, str], DatasetLease] = {}
        self.next_file = 0
        self.lock = Lock()
        if directory is not None and not self.files:
            raise ValueError(f"no client-*.jsonl training shards found in {directory}")

    @property
    def available(self) -> bool:
        return bool(self.files)

    def start(self, name: str, session: str) -> dict:
        key = (name, session)
        with self.lock:
            lease = self.leases.get(key)
            if lease is None:
                if not self.files:
                    raise ValueError("the server has no training shards for clients without local data")
                shard = self.files[self.next_file % len(self.files)]
                self.next_file += 1
                lease = DatasetLease(shard, shard.stat().st_size)
                self.leases[key] = lease
            return {
                "kind": "dataset", "shard": lease.shard.name, "bytes": lease.size,
                "chunk": DATASET_CHUNK,
            }

    def chunk(self, name: str, session: str, shard: str, offset: int) -> dict:
        key = (name, session)
        with self.lock:
            lease = self.leases.get(key)
            if lease is None:
                raise ValueError("request a dataset before reading its chunks")
            if lease.shard.name != shard:
                raise ValueError("this client session is assigned a different shard")
            if not 0 <= offset <= lease.size:
                raise ValueError("dataset offset is outside the assigned shard")
            with lease.shard.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(DATASET_CHUNK)
            return {
                "kind": "dataset-chunk", "offset": offset, "next": offset + len(data),
                "bytes": lease.size, "data": base64.b64encode(data).decode("ascii"),
            }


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
        dynamic: bool = False, datasets: DatasetStore | None = None,
    ):
        self.options, self.config, self.settings = options, config, settings
        self.maximum, self.emit = maximum, emit
        self.requires_local_data = requires_local_data
        self.supported_precisions = supported_precisions
        self.dynamic = dynamic
        self.datasets = datasets
        self.condition = Condition()
        self.peers: dict[str, Peer] = {}
        self.by_id: dict[int, Peer] = {}
        self.arrivals: dict[str, Arrival] = {}
        self.sealed = False
        self.final: dict | None = None

    def _register(self, fields: dict, name: str, session: str) -> Packet:
        if self.final is not None:
            raise ValueError("this server run has finished")
        previous = self.peers.get(name)
        if previous:
            if not hmac.compare_digest(previous.session, session):
                raise ValueError(f"device ID {name} already belongs to a client in this run")
            if self.dynamic and previous.left:
                previous.left = False
                self.emit({"event": "reconnected", "client": previous.profile.client_id, "device": name})
                self.condition.notify_all()
            previous.last_seen = monotonic()
            return Packet({"kind": "registered", "options": self.options, "profile": asdict(previous.profile)})
        if self.sealed and not self.dynamic:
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
        kind = fields.get("kind")
        if kind == "hello":
            return Packet({
                "kind": "hello", "options": self.options,
                "dataset": bool(self.datasets and self.datasets.available),
            })
        if kind in ("dataset-start", "dataset-chunk"):
            if self.final is not None:
                raise ValueError("this server run has finished")
            if not self.requires_local_data:
                raise ValueError("this workload does not use a training dataset")
            if self.datasets is None:
                raise ValueError("the server has no training shards available")
            name, session = fields.get("device"), fields.get("session")
            if not isinstance(name, str) or not IDENTITY.fullmatch(name) or not isinstance(session, str) or not SESSION.fullmatch(session):
                raise ValueError("invalid device ID or session")
            if kind == "dataset-start":
                return Packet(self.datasets.start(name, session))
            shard = fields.get("shard")
            if not isinstance(shard, str) or not shard:
                raise ValueError("dataset-chunk requires a shard name")
            offset = integer(fields, "offset", 0, 1_000_000_000)
            return Packet(self.datasets.chunk(name, session, shard, offset))
        name, session = fields.get("device"), fields.get("session")
        if not isinstance(name, str) or not IDENTITY.fullmatch(name) or not isinstance(session, str) or not SESSION.fullmatch(session):
            raise ValueError("invalid device ID or session")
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

    def active_profiles(self) -> dict[int, Profile]:
        with self.condition:
            return {key: peer.profile for key, peer in self.by_id.items() if not peer.left}

    def wait(self, timeout: float) -> None:
        with self.condition:
            self.condition.wait(timeout)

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

    def train_round(self, jobs: Sequence[Job], *, stop: Event | None = None) -> dict[int, TrainingResult]:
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
            if stop is not None and stop.is_set():
                break
            with self.condition:
                arrived = [self.arrivals.pop(key) for key in pending if key in self.arrivals]
                left = now + self.settings.reply_timeout - monotonic()
                if not arrived and left > 0:
                    self.condition.wait(min(left, 0.25) if stop is not None else left)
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


def run_dynamic_sync(
    config: RunConfig, initial: Adapter, evaluate: Callable[[Adapter], dict],
    mailbox: Mailbox, emit: EventSink, stop: Event, *,
    save_final: SaveFinal | None = None, save_commit: SaveFinal | None = None,
    evaluate_on_commit: bool = False,
) -> None:
    """Run round-based methods while clients may join or leave between rounds."""
    buffer = UpdateBuffer(config, initial, config.max_wait)
    attempts: dict[int, int] = {}
    emit({"event": "initial", "version": buffer.version, **precision_metadata(()), **evaluate(initial)})
    while not stop.is_set():
        active = mailbox.active_profiles()
        for client_id in active:
            attempts.setdefault(client_id, 0)
        ready = [
            profile for client_id, profile in sorted(active.items())
            if attempts.get(client_id, 0) < config.ticks
        ]
        if not ready:
            mailbox.wait(0.25)
            continue
        jobs = {}
        for profile in ready:
            attempt = attempts[profile.client_id]
            jobs[profile.client_id] = buffer.job(profile, attempt)
            attempts[profile.client_id] = attempt + 1
        trained = mailbox.train_round(list(jobs.values()), stop=stop)
        now = monotonic()
        replies = []
        for client_id, result in sorted(trained.items()):
            job = jobs.get(client_id)
            if job is None:
                continue
            try:
                job.validate(result.adapter)
            except ValueError as error:
                emit({
                    "event": "result", "status": "invalid", "client": client_id,
                    "attempt": job.tick, "dispatch_version": job.version, "reason": str(error),
                })
                continue
            replies.append(Reply(job, result.adapter))
        for reply in replies:
            buffer.offer(reply, now)
        accepted = buffer.commit(now, force=True, emit=emit)
        if accepted:
            if save_commit is not None:
                save_commit(buffer.version, buffer.current)
            metrics = evaluate(buffer.current) if evaluate_on_commit else {}
            emit({"event": "commit", "version": buffer.version, "accepted_ages": accepted, **metrics})
        emit({
            "event": "tick", "version": buffer.version, "accepted": accepted,
            "missing": sorted(set(jobs) - set(trained)), "trained": len(trained),
        })
    metrics = evaluate(buffer.current)
    if save_final is not None:
        save_final(buffer.version, buffer.current)
    emit({"event": "final", "version": buffer.version, **metrics})


def run_dynamic_buffered(
    config: RunConfig, settings: LiveSettings, initial: Adapter, evaluate: Callable[[Adapter], dict],
    mailbox: Mailbox, emit: EventSink, stop: Event, *,
    save_final: SaveFinal | None = None, save_commit: SaveFinal | None = None,
    evaluate_on_commit: bool = False,
) -> None:
    """Continuously dispatch buffered methods to the clients that currently need jobs."""
    buffer = UpdateBuffer(config, initial, settings.buffer_wait)
    pending: dict[str, Pending] = {}
    attempts: dict[int, int] = {}
    outcomes: Counter[str] = Counter()
    emit({"event": "initial", "version": buffer.version, **precision_metadata(()), **evaluate(initial)})

    def result_event(task: Pending, status: str, now: float, **details) -> dict:
        outcomes[status] += 1
        return {
            "event": "result", "status": status, "client": task.client_id,
            "attempt": task.job.tick, "dispatch_version": task.job.version,
            "server_version": buffer.version, "elapsed_seconds": now - task.sent_at,
            **details,
        }

    while not stop.is_set():
        active = mailbox.active_profiles()
        for client_id in active:
            attempts.setdefault(client_id, 0)
        if pending:
            for arrival in mailbox.collect(pending):
                task = pending.pop(arrival.message_id, None)
                if task is None:
                    continue
                now = monotonic()
                received_at = now if arrival.received_at is None else arrival.received_at
                if received_at - task.sent_at >= settings.reply_timeout:
                    emit(result_event(task, "timed-out", now))
                    continue
                if arrival.result is None:
                    emit(result_event(task, arrival.status, now, reason=arrival.reason))
                    continue
                result = arrival.result
                try:
                    task.job.validate(result.adapter)
                except (KeyError, TypeError, ValueError) as error:
                    emit(result_event(task, "invalid", now, reason=str(error)))
                    continue
                reason = buffer.offer(Reply(task.job, result.adapter), now)
                emit(result_event(
                    task, reason or "buffered", now, age=buffer.version - task.job.version,
                    input_tokens=result.input_tokens, supervised_tokens=result.supervised_tokens,
                    frozen_parameter_bytes=result.frozen_parameter_bytes,
                ))
        now = monotonic()
        for message_id, task in list(pending.items()):
            if now - task.sent_at >= settings.reply_timeout:
                del pending[message_id]
                emit(result_event(task, "timed-out", now))
        accepted = buffer.commit(
            now, force=False, policy_log=None, measurement=None, emit=emit, defer_influence=True,
        )
        if accepted:
            if save_commit is not None:
                save_commit(buffer.version, buffer.current)
            metrics = evaluate(buffer.current) if evaluate_on_commit else {}
            emit({"event": "commit", "version": buffer.version, "accepted_ages": accepted, **metrics})
        busy = {task.node for task in pending.values()}
        outgoing = []
        for client_id, profile in sorted(active.items()):
            if client_id in busy or attempts.get(client_id, 0) >= config.ticks or buffer.has_client(client_id):
                continue
            job = buffer.job(profile, attempts[client_id])
            attempts[client_id] += 1
            outgoing.append(Pending(client_id, job, now))
        if outgoing:
            ids = mailbox.dispatch(outgoing)
            if not ids:
                ids = [""] * len(outgoing)
            for task, message_id in zip(outgoing, ids, strict=True):
                if not message_id:
                    emit(result_event(task, "dispatch-rejected", monotonic()))
                    continue
                pending[message_id] = task
                emit({
                    "event": "dispatch", "client": task.client_id, "attempt": task.job.tick,
                    "dispatch_version": task.job.version,
                    "adapter_download_bytes": task.job.download_bytes(),
                })
        stop.wait(0.1)
    metrics = evaluate(buffer.current)
    if save_final is not None:
        save_final(buffer.version, buffer.current)
    emit({
        "event": "final", "version": buffer.version, "attempted": sum(attempts.values()),
        "outcomes": dict(outcomes), **metrics,
    })


def serve(
    network: Network, config: RunConfig, settings: LiveSettings, *,
    client_options: dict, load_backend: Callable[[], Backend], emit: EventSink,
    save_final: SaveFinal | None = None, save_commit: SaveFinal | None = None, measure: bool = False, token: str = "",
    requires_local_data: bool = False, supported_precisions: tuple[str, ...] = CLIENT_PRECISIONS,
    evaluate_on_commit: bool = False, defer_diagnostics: bool = False,
    dynamic: bool = False, stop: Event | None = None, dataset_dir: Path | None = None,
) -> None:
    """Coordinate clients for any task that supplies a LoRA backend."""
    datasets = DatasetStore(dataset_dir) if dataset_dir is not None else None
    mailbox = Mailbox(
        client_options, config, settings, network.max_clients, emit,
        requires_local_data=requires_local_data, supported_precisions=supported_precisions,
        dynamic=dynamic, datasets=datasets,
    )
    stop = stop if stop is not None else Event()
    with TCPServer(network.address, mailbox, token) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        emit({"event": "listening", "host": server.server_address[0], "port": server.server_address[1]})
        try:
            if dynamic:
                backend = load_backend()
                initial, evaluate = backend.initial_adapter(config.global_rank), backend.evaluate
                if config.synchronous:
                    run_dynamic_sync(
                        config, initial, evaluate, mailbox, emit, stop,
                        save_final=save_final, save_commit=save_commit, evaluate_on_commit=evaluate_on_commit,
                    )
                else:
                    run_dynamic_buffered(
                        config, settings, initial, evaluate, mailbox, emit, stop,
                        save_final=save_final, save_commit=save_commit, evaluate_on_commit=evaluate_on_commit,
                    )
                mailbox.finish()
                sleep(network.shutdown_grace)
                return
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

    stop = Event()
    if args.dynamic:
        def request_stop(*_args):
            stop.set()

        for number in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(number, request_stop)
            except (OSError, ValueError):
                pass

    with publisher as artifacts:
        serve(
            Network((args.listen, args.port), args.min_clients, args.max_clients, args.join_timeout,
                    args.join_window, args.shutdown_grace),
            config, settings, client_options=options, load_backend=load_backend, emit=emit,
            save_final=save_final if args.checkpoint else None,
            save_commit=artifacts.submit if artifacts is not None else None, measure=args.measure,
            token=os.environ.get(TOKEN_ENV, ""), requires_local_data=tinystories,
            supported_precisions=("fp32",) if llama or args.model == "fixture" else CLIENT_PRECISIONS,
            defer_diagnostics=tinystories, dynamic=args.dynamic, stop=stop if args.dynamic else None,
            dataset_dir=args.dataset_dir,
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
    parser.add_argument("--dataset-dir", type=Path, help="directory of client-*.jsonl shards for clients without local data")
    parser.add_argument("--dynamic", action="store_true", help="keep accepting clients and training each for --ticks jobs until stopped")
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
