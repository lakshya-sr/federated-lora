"""ClientApp entry point for a single local training task."""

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
    backend = get_backend(str(context.run_config["model"]), int(context.run_config["seed"]))
    return Message(
        RecordDict({
            "adapter": encode_adapter(backend.train(job)),
            "job": ConfigRecord({"tick": job.tick, "version": job.version}),
        }),
        reply_to=message,
    )
