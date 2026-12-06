# MASSIVE intent classification with BERT-Tiny

Run these commands from the repository root with the project installed.

```sh
python -m pip install -e './scripts[training]'
python -m fedlora.demos.massive --clients 3 --rounds 6 --method compact
```

For the dashboard, run `python -m fedlora.dashboard --port 8771`, then open
`http://127.0.0.1:8771/#classification/massive`. Choose 3–5 devices, the
number of training jobs per device, an aggregation method, and optional upload
dropout. The dashboard shows each device's domains and local steps, aggregation,
evaluation by adapter version, and side-by-side intent predictions.

The demo downloads the official [Amazon MASSIVE 1.1](https://github.com/alexa/massive)
archive once, caches US English JSONL and the pinned
[Google BERT-Tiny checkpoint](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)
under `outputs/massive-cache`, and predicts all 60 intent labels. Use `--cache`
to select a different cache or `--dataset-file` to provide an existing official
`en-US.jsonl`.

1. **Baseline.** Google provides a pretrained encoder. The demo fits a 60-way
   linear head on a stratified 20% reservation from the official training split
   and freezes it. The encoder and this same head form the starting classifier
   for all comparisons. The classifier has about 4.38M parameters.
2. **Federated training.** Each of the 18 domains is assigned to one client.
   Clients receive disjoint training shards, train PEFT LoRA on the attention
   query and value projections, and upload adapter factors to the shared TCP
   server. The training loss combines cross-entropy over local intents with
   cross-entropy over all intents (weights 0.8 and 0.2). Ranks and local step
   counts vary by device. FedIT uses a common rank of 8.
3. **Evaluation.** The server reports accuracy and cross-entropy on the
   official validation split at the start and after aggregation. The final
   evaluation compares the baseline, shared adapter, and each device's
   local-only adapter on the official test split. For each device, look at
   accuracy on intents absent from its shard to measure what it gains from other
   devices. Its local-only control uses the same shard, rank, and step budget.

The run writes `results.json`, `events.jsonl`, `intent-head.npz`, and, when at
least one update is merged, `global-intent-adapter.npz`. The CLI prints the
output location. Dashboard runs are saved under `outputs/dashboard/massive/`.
The saved head and adapter can be compared from Python:

```python
from pathlib import Path
from fedlora.demos.massive.runtime import compare_predictions

print(compare_predictions(Path("outputs/massive/YOUR_RUN"), "Will it rain tonight?"))
```

## Offline rehearsal

Install the [pinned CPU environment](../../../../README.md#reproduce-the-cpu-demo-environment)
and complete one online run to populate `outputs/massive-cache`. Keep that
cache and the saved run directory on the demo machine. With the cache in
place, run the same three-device comparison for three seeds:

```sh
export HF_HUB_OFFLINE=1
for seed in 17 23 41; do
  python -m fedlora.demos.massive --seed "$seed" --output "outputs/rehearsal/massive-$seed" || break
done
```

Check that all three runs score the 2,974 official test examples, save an
adapter, and report matched local-only controls. Compare accuracy and loss
across seeds. For the dashboard rehearsal, start a run, confirm that clients
upload and the server commits, and check the export and prediction panes.
Use the Python example above in a new process to verify that the saved head
and adapter load independently of the training server.
