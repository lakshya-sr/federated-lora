# Incident classification and knowledge transfer

Run these commands from the repository root with the project installed.

```sh
python -m fedlora.dashboard --port 8771
python -m fedlora.demos.classification --rounds 4 --method compact
```

Open [Classification demo](http://127.0.0.1:8771/#classification) and select
**Run demo** to follow the experiment in one browser view. The CLI command runs
the same experiment headlessly. Compact SVD, dense SVD, and FedIT are available.
Configure rounds, seed, and the probability of skipping an upload.

The demo fits a 32,932-parameter NumPy classifier on generic synthetic incident
reports and freezes the base weights. Three separate CPU processes fine-tune LoRA
adapters via the shared TCP server. The model and dataset are generated locally
and require no model or dataset downloads.

| Desk | Labels in its training shard | Reports | LoRA rank | Steps per job |
| --- | --- | ---: | ---: | ---: |
| Market Data Desk | Market data, exchange connectivity | 192 | 8 | 12 |
| Trading Gateway | Exchange connectivity, order handling | 128 | 4 | 9 |
| Post-Trade Ops | Order handling, reconciliation | 64 | 2 | 6 |

FedIT sets every rank to 8. The server evaluates the pretrained classifier
before dispatching work, the shared classifier after aggregation, and the
finished adapter against the same holdouts. Each device also fits an isolated
adapter using the same local budget and reports its scores. The **Knowledge
transfer** table defaults to categories absent from each desk's training shard
and can also show observed categories or all four labels. The synthetic holdouts
use distinct wording and templates. **Classify an incident** runs the pretrained
and shared models side by side.

The console streams each device's steps and upload status, server commits,
and accuracy and cross-entropy by adapter version. The CLI writes `results.json`,
`events.jsonl`, and the saved classifier weights under
`outputs/classification/<run-id>/`. Browser runs save the same records under
`outputs/dashboard/classification/<run-id>/`.
