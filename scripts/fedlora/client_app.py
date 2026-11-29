"""ClientApp entry point for a single local training task."""

from time import sleep

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from .backends import get_backend
from .flower_records import decode_adapter, encode_adapter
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
    )
    job = Job(
        profile=profile,
        tick=int(config["tick"]),
        version=int(config["version"]),
        initial=decode_adapter(message.content.array_records["adapter"]),
    )
    options = context.run_config
    backend = get_backend(
        str(options["model"]),
        int(options["seed"]),
        dataset_dir=str(options["dataset-dir"]),
        max_length=int(options["max-length"]),
        eval_max_examples=int(options["eval-max-examples"]),
        learning_rate=float(options["learning-rate"]),
    )
    result = backend.train(job)
    reply_delay = float(config.get("reply-delay", 0.0))
    if reply_delay:
        sleep(reply_delay)
    return Message(
        RecordDict({
            "adapter": encode_adapter(result.adapter),
            "job": ConfigRecord({
                "tick": job.tick,
                "version": job.version,
                "input-tokens": result.input_tokens,
                "supervised-tokens": result.supervised_tokens,
            }),
        }),
        reply_to=message,
    )
