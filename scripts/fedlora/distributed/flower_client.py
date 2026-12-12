"""ClientApp entry point for a single local training task."""

from time import sleep

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from ..backends import get_backend
from ..aggregation import METHODS
from ..flower_records import decode_adapter, encode_adapter
from ..profiles import Profile
from .training import local_job
from ..telemetry import file_sink, startup_stage


app = ClientApp()


@app.train()
def train(message: Message, context: Context) -> Message:
    config = message.content.config_records["job"]
    profile = Profile(
        client_id=int(config["client-id"]),
        rank=int(config["rank"]),
        steps=int(config["steps"]),
        examples=int(config["examples"]),
        delay_ticks=0,
        precision=str(config.get("precision", "fp32")),
    )
    options = context.run_config
    seed = int(options["seed"])
    tick, version = int(config["tick"]), int(config["version"])
    emit = file_sink(str(options.get("telemetry-path", "")))
    identity = {"client": profile.client_id, "attempt": tick, "dispatch_version": version}
    if emit is not None:
        emit({"event": "client-start", **identity})
    backend = get_backend(
        str(options["model"]),
        seed,
        dataset_dir=str(options["dataset-dir"]),
        max_length=int(options["max-length"]),
        eval_max_examples=int(options["eval-max-examples"]),
        learning_rate=float(options["learning-rate"]),
        tinystories_demo=bool(options.get("tinystories-demo", False)),
        profile_role="flower-client",
        llama_bundle=str(options.get("llama-bundle", "")),
    )
    method = str(config.get("method", "compact"))
    records = message.content.array_records
    backbone = decode_adapter(records["backbone-delta"]) if "backbone-delta" in records else None
    job = local_job(
        backend, profile, tick, version, method, seed,
        decode=lambda basis: decode_adapter(records["adapter"], shared_a=basis),
        backbone=backbone, shared_digest=config.get("shared-a-digest"),
    )

    def progress(step: int) -> None:
        if emit is not None:
            emit({"event": "client-step", **identity, "step": step, "steps": profile.steps})

    with startup_stage("flower-client", "training"):
        result = backend.train(job, progress=progress if emit is not None else None)
    job.validate(result.adapter)
    reply_delay = float(config.get("reply-delay", 0.0))
    if reply_delay:
        sleep(reply_delay)
    if emit is not None:
        emit({"event": "client-upload", **identity, "bytes": job.upload_bytes(result.adapter)})
    return Message(
        RecordDict({
            "adapter": encode_adapter(result.adapter, only_b=METHODS[method].shared_basis),
            "job": ConfigRecord({
                "tick": job.tick,
                "version": job.version,
                "precision": job.profile.precision,
                "input-tokens": result.input_tokens,
                "supervised-tokens": result.supervised_tokens,
                "frozen-parameter-bytes": result.frozen_parameter_bytes,
            }),
        }),
        reply_to=message,
    )
