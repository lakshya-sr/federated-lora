"""ClientApp entry point for a single local training task."""

from time import sleep

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from .backends import get_backend
from .baselines import fresh_adapter
from .flower_records import a_digest, decode_adapter, encode_adapter
from .profiles import Profile
from .simulation import Job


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
    backend = get_backend(
        str(options["model"]),
        seed,
        dataset_dir=str(options["dataset-dir"]),
        max_length=int(options["max-length"]),
        eval_max_examples=int(options["eval-max-examples"]),
        learning_rate=float(options["learning-rate"]),
    )
    method = str(config.get("method", "compact"))
    tick, version = int(config["tick"]), int(config["version"])
    records = message.content.array_records
    backbone_delta = None
    if method == "flora":
        if "backbone-delta" in records:
            backbone_delta = decode_adapter(records["backbone-delta"])
        template = backbone_delta if backbone_delta is not None else backend.initial_adapter(profile.rank)
        initial = fresh_adapter(template, profile.rank, seed, tick, profile.client_id)
    else:
        shared_a = backend.initial_adapter(profile.rank) if method == "ffa-lora" else None
        if shared_a is not None and a_digest(shared_a) != config["shared-a-digest"]:
            raise ValueError("locally initialized FFA-LoRA A differs from the server basis")
        initial = decode_adapter(records["adapter"], shared_a=shared_a)
    job = Job(profile, tick, version, initial, method, backbone_delta)
    result = backend.train(job)
    job.validate(result.adapter)
    reply_delay = float(config.get("reply-delay", 0.0))
    if reply_delay:
        sleep(reply_delay)
    return Message(
        RecordDict({
            "adapter": encode_adapter(result.adapter, only_b=method == "ffa-lora"),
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
