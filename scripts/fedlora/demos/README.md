# Local demos

Run the commands from the repository root with the project installed.

## Run the TCP demo

```sh
bash scripts/demo.sh --clients 3 --ticks 4
bash scripts/demo.sh outputs/dolly-seed17 --clients 3 --ticks 4
```

Both commands start the standalone TCP server and separate randomized client
processes. The first exercises the NumPy fixture. The second trains full
TinyStories on separate Dolly shards and writes a checkpoint to the run
directory printed at completion. Add `--method fedit` to switch aggregation
rules or `--dropout-rate 0` to deliver all uploads. The server records training,
dropout, and aggregation events in `events.jsonl`. Open a saved checkpoint with
`python -m fedlora.inference --checkpoint PATH`.

## Incident classification

See the [classification demo](classification/README.md).

## MASSIVE intent classification

See the [BERT-Tiny and MASSIVE demo](massive/README.md).
