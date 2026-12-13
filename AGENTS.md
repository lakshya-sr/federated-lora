# Working in Federated LoRA

This repository is a Flower and TCP toolkit for LoRA fine-tuning on heterogeneous devices. Start each task from the user's request and current repository state.

- Read [STATE.md](STATE.md) for the current handoff, run instructions, and research record.
- Read [TASKS.md](TASKS.md) for planned work, dependencies, and completion criteria. Work on the task the user selects.

## Code boundaries

- `flower/` is a pinned upstream submodule. Keep project features in `scripts/fedlora/`. When work specifically targets `flower/`, follow its nested instructions.
- Keep Flower and TCP entry points under `scripts/fedlora/distributed/`. Preserve transport-independent scheduling and aggregation so both paths can share them.
- Keep aggregation rules in `scripts/fedlora/aggregation/`. Extend the existing registry and keep each algorithm independently testable.
- Keep task-specific models, adapters, data preparation, launchers, and UI under `scripts/fedlora/demos/`. A demo can supply its own `Backend` to the shared federation layer. Limit demo-specific behavior to its own entry points.
- Reuse the current implementation and direct imports. Add an abstraction or module when it removes real duplication or establishes a distinct responsibility.

## Verification and handoff

- Check `git status --short` at the start. Preserve user changes and generated evidence relevant to the task. Use focused commits for completed work and report their IDs.
- Follow the [pinned CPU setup](#reproduce-the-cpu-demo-environment) when preparing a fresh environment. From the repository root, run the relevant tests or the full suite as appropriate.

  ```sh
  HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python -m unittest discover -s tests -v
  ```

- Check the feature through its normal CLI, dashboard, or packaged entry point when the change affects that path. For performance claims, record the model, hardware, workload, and comparison settings.
- Put generated runs in `outputs/`. Retain completed reports, needed data and offline caches, useful checkpoints, and release archives. Prefer removing temporary build files and incomplete runs during requested cleanup.
- When a task changes durable project state, update the relevant section of `STATE.md` and the corresponding entry in `TASKS.md`. Record what was verified and what still needs evidence.

## Reproduce the CPU demo environment

From the repository root on Linux x86-64 with CPython 3.13:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/requirements-cpu-linux-py313.txt
python -m pip install --no-build-isolation --no-deps -e ./scripts
python -m pip check
python -m unittest discover -s tests -v
python -m fedlora.demos --clients 3 --ticks 2 --dropout-rate 0
```

The pinned CPU environment covers the MASSIVE intent demo and the Flower
and TCP runners. The low-precision and report extras have separate dependencies.
The GitHub Actions workflow runs the regression suite and the TCP fixture
without downloading model weights or datasets.

For a dashboard rehearsal, choose the model, aggregation method, and
execution mode under **Next run**. Use the [local TCP commands](STATE.md#run-independent-clients-over-tcp)
when checking independent workers, and the [LLaMA launch example](STATE.md#launch-local-tinystories-llama-clients)
when checking explicit device IDs, shards, and model bundle paths.

For a release rehearsal, run MASSIVE once online to cache its model and data.
Then use the cached files to check three seeds, confirm the dashboard can stop
and start a run, and load the saved adapter in a fresh Python process.
See the [MASSIVE rehearsal commands](STATE.md#offline-rehearsal).
