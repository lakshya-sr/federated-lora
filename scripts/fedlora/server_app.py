"""ServerApp transport for the shared five-device experiment."""

import json
import logging
from collections.abc import Sequence

from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

from .backends import get_backend
from .flower_records import decode_adapter, encode_adapter
from .profiles import device_profiles
from .simulation import Job, RunConfig, TrainingResult, simulate


app = ServerApp()
logger = logging.getLogger(__name__)


@app.main()
def main(grid: Grid, context: Context) -> None:
    options = context.run_config
    method = str(options["method"])
    config = RunConfig(
        seed=int(options["seed"]),
        ticks=int(options["ticks"]),
        method=method,
        outages=str(options["outages"]),
        dropout_rate=float(options["dropout-rate"]),
        global_rank=8 if method == "fedit" else 16,
        example_cap=int(options["example-cap"]),
        clip_norm=float(options["clip-norm"]),
        staleness_power=float(options["staleness-power"]),
    )
    backend = get_backend(
        str(options["model"]),
        config.seed,
        dataset_dir=str(options["dataset-dir"]),
        max_length=int(options["max-length"]),
        eval_max_examples=int(options["eval-max-examples"]),
        learning_rate=float(options["learning-rate"]),
    )
    profiles = device_profiles(
        fixed_rank=config.global_rank if method == "fedit" else None,
        counts=backend.counts,
    )
    nodes = sorted(grid.get_node_ids())
    if len(nodes) != len(profiles):
        raise ValueError(f"expected {len(profiles)} Flower nodes, got {len(nodes)}")
    clients = dict(zip(nodes, (profile.client_id for profile in profiles)))

    def train_batch(jobs: Sequence[Job]) -> dict[int, TrainingResult]:
        requests = []
        by_client = {job.profile.client_id: job for job in jobs}
        for node, client_id in clients.items():
            job = by_client[client_id]
            request = RecordDict({
                "adapter": encode_adapter(job.initial),
                "job": ConfigRecord({
                    "client-id": client_id,
                    "tick": job.tick,
                    "version": job.version,
                    "rank": job.profile.rank,
                    "steps": job.profile.steps,
                    "examples": job.profile.examples,
                }),
            })
            requests.append(Message(request, node, "train", group_id=str(job.tick)))

        trained = {}
        for response in grid.send_and_receive(requests, timeout=120):
            client_id = clients.get(response.metadata.src_node_id)
            if client_id not in by_client or client_id in trained or not response.has_content():
                continue
            job = by_client[client_id]
            try:
                returned = response.content.config_records["job"]
                if (returned["tick"], returned["version"]) != (job.tick, job.version):
                    raise ValueError("reply references a different training task")
                input_tokens = int(returned["input-tokens"])
                supervised_tokens = int(returned["supervised-tokens"])
                if not 0 <= supervised_tokens <= input_tokens:
                    raise ValueError("invalid training token counts")
                trained[client_id] = TrainingResult(
                    decode_adapter(response.content.array_records["adapter"]),
                    input_tokens,
                    supervised_tokens,
                )
            except (KeyError, ValueError) as error:
                logger.warning("Rejected training reply from client %s: %s", client_id, error)
        return trained

    initial = backend.initial_adapter(config.global_rank)
    for row in simulate(config, initial, train_batch, backend.evaluate, profiles=profiles):
        print(json.dumps(row, sort_keys=True), flush=True)
