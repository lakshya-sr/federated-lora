"""Serialize only adapter factors and the metadata needed for a training task."""

from hashlib import sha256

from flwr.app import Array, ArrayRecord, ConfigRecord, Message, RecordDict

from .adapters import Adapter, Factors
from .simulation import Job, TrainingResult


def a_digest(adapter: Adapter) -> str:
    digest = sha256()
    for name, pair in sorted(adapter.items()):
        digest.update(name.encode("utf-8"))
        digest.update(pair.a.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def encode_adapter(adapter: Adapter, *, only_b: bool = False) -> ArrayRecord:
    return ArrayRecord({
        f"{name}:{factor}": Array.from_numpy_ndarray(value)
        for name, pair in adapter.items()
        for factor, value in (("a", pair.a), ("b", pair.b))
        if not only_b or factor == "b"
    })


def decode_adapter(record: ArrayRecord, shared_a: Adapter | None = None) -> Adapter:
    if shared_a is not None:
        expected = {f"{name}:b" for name in shared_a}
        if set(record) != expected:
            raise ValueError("FFA-LoRA replies and requests must carry exactly the B factors")
        return {
            name: Factors(pair.a, record[f"{name}:b"].numpy().astype("float32"))
            for name, pair in shared_a.items()
        }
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
        "job": ConfigRecord({
            "client-id": job.profile.client_id,
            "tick": job.tick,
            "version": job.version,
            "rank": job.profile.rank,
            "steps": job.profile.steps,
            "examples": job.profile.examples,
            "precision": job.profile.precision,
            "reply-delay": reply_delay,
            "method": job.method,
        }),
    })
    if job.method == "flora":
        if job.backbone_delta is not None:
            request["backbone-delta"] = encode_adapter(job.backbone_delta)
    else:
        request["adapter"] = encode_adapter(job.initial, only_b=job.method == "ffa-lora")
        if job.method == "ffa-lora":
            request.config_records["job"]["shared-a-digest"] = a_digest(job.initial)
    return Message(request, node, "train", ttl=ttl, group_id=str(job.tick))


def read_training_result(response: Message, job: Job) -> TrainingResult:
    returned = response.content.config_records["job"]
    if (returned["tick"], returned["version"]) != (job.tick, job.version):
        raise ValueError("reply references a different training task")
    if returned.get("precision", "fp32") != job.profile.precision:
        raise ValueError("reply reports a different client precision")
    input_tokens = int(returned["input-tokens"])
    supervised_tokens = int(returned["supervised-tokens"])
    frozen_parameter_bytes = int(returned.get("frozen-parameter-bytes", 0))
    if not 0 <= supervised_tokens <= input_tokens:
        raise ValueError("invalid training token counts")
    if frozen_parameter_bytes < 0:
        raise ValueError("invalid frozen parameter byte count")
    return TrainingResult(
        decode_adapter(
            response.content.array_records["adapter"],
            shared_a=job.initial if job.method == "ffa-lora" else None,
        ),
        input_tokens,
        supervised_tokens,
        frozen_parameter_bytes,
    )
