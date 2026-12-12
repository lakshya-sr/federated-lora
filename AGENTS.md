# Working in Federated LoRA

This repository is a Flower and TCP toolkit for LoRA fine-tuning on heterogeneous devices. Start each task from the user's request and current repository state.

- Read [PROJECT_STATE.md](PROJECT_STATE.md) for the current handoff and verification record.
- Read [TASKS.md](TASKS.md) for planned work, dependencies, and completion criteria. Work on the task the user selects.
- Use [README.md](README.md) for commands and [PROJECT_DETAILS.md](PROJECT_DETAILS.md) for historical implementation and experiment details.

## Code boundaries

- `flower/` is a pinned upstream submodule. Keep project features in `scripts/fedlora/`. When work specifically targets `flower/`, follow its nested instructions.
- Keep Flower and TCP entry points under `scripts/fedlora/distributed/`. Preserve transport-independent scheduling and aggregation so both paths can share them.
- Keep aggregation rules in `scripts/fedlora/aggregation/`. Extend the existing registry and keep each algorithm independently testable.
- Keep task-specific models, adapters, data preparation, launchers, and UI under `scripts/fedlora/demos/`. A demo can supply its own `Backend` to the shared federation layer. Limit demo-specific behavior to its own entry points.
- Reuse the current implementation and direct imports. Add an abstraction or module when it removes real duplication or establishes a distinct responsibility.

## Verification and handoff

- Check `git status --short` at the start. Preserve user changes and generated evidence relevant to the task. Use focused commits for completed work and report their IDs.
- Follow the [pinned CPU setup](README.md#reproduce-the-cpu-demo-environment) when preparing a fresh environment. From the repository root, run the relevant tests or the full suite as appropriate.

  ```sh
  HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python -m unittest discover -s tests -v
  ```

- Check the feature through its normal CLI, dashboard, or packaged entry point when the change affects that path. For performance claims, record the model, hardware, workload, and comparison settings.
- Put generated runs in `outputs/`. Retain completed reports, needed data and offline caches, useful checkpoints, and release archives. Prefer removing temporary build files and incomplete runs during requested cleanup.
- When a task changes durable project state, update the relevant section of `PROJECT_STATE.md` and the corresponding entry in `TASKS.md`. Record what was verified and what still needs evidence.
