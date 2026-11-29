"""Serialize only adapter factors and the metadata needed for a training task."""

from flwr.app import Array, ArrayRecord, ConfigRecord, Message, RecordDict

from .adapters import Adapter, Factors
from .simulation import Job, TrainingResult


def encode_adapter(adapter: Adapter) -> ArrayRecord:
    return ArrayRecord({
        f"{name}:{factor}": Array.from_numpy_ndarray(value)
        for name, pair in adapter.items()
        for factor, value in (("a", pair.a), ("b", pair.b))
    })


def decode_adapter(record: ArrayRecord) -> Adapter:
    pairs = {}
    for key, value in record.items():
        name, factor = key.rsplit(":", 1)
        pairs.setdefault(name, {})[factor] = value.numpy()
    return {
        name: Factors(pair["a"].astype("float32"), pair["b"].astype("float32"))
        for name, pair in pairs.items()
    }


def train_message(
    node: int, job: Job, *, ttl: float | None = None, reply_delay: float = 0.0
) -> Message:
    request = RecordDict({
        "adapter": encode_adapter(job.initial),
        "job": ConfigRecord({
            "client-id": job.profile.client_id,
            "tick": job.tick,
            "version": job.version,
            "rank": job.profile.rank,
            "steps": job.profile.steps,
            "examples": job.profile.examples,
            "reply-delay": reply_delay,
        }),
    })
    return Message(request, node, "train", ttl=ttl, group_id=str(job.tick))


def read_training_result(response: Message, job: Job) -> TrainingResult:
    returned = response.content.config_records["job"]
    if (returned["tick"], returned["version"]) != (job.tick, job.version):
        raise ValueError("reply references a different training task")
    input_tokens = int(returned["input-tokens"])
    supervised_tokens = int(returned["supervised-tokens"])
    if not 0 <= supervised_tokens <= input_tokens:
        raise ValueError("invalid training token counts")
    return TrainingResult(
        decode_adapter(response.content.array_records["adapter"]),
        input_tokens,
        supervised_tokens,
    )
