# Federated LoRA

`flower/` pins the upstream Flower 1.43.0 source as a Git submodule.
`scripts/` contains the experiment code, including the Flower App and a sequential runner.
`tests/` contains checks for the shared simulation and the optional integrations.

## Run the five-client smoke test

Run from the repository root with Python 3.11–3.13 and NumPy installed.

```sh
PYTHONPATH=scripts python3 -m fedlora.run --ticks 8
PYTHONPATH=scripts python3 -m unittest discover -s tests -v
```

This run trains a small linear LoRA fixture and prints one JSON record per
simulation tick. It exercises five client profiles, a seeded outage
trace, delayed replies, clipping, capped weights, and staleness discounting.
The initial and committed states include fixture MSE. The byte counts measure
simulated delivered adapter payloads, excluding Flower transport framing.

The available methods are `fedit` (rank 8, synchronous factor averaging),
`dense` (dense SVD), and `compact` (QR-reduced SVD). Both SVD modes use the
same buffered update policy. Set `--example-cap 0`, `--clip-norm 0`, or
`--staleness-power 0` to disable the corresponding policy. Choose
`--outages none`, `random`, `bursty`, or `correlated`, with
`--dropout-rate` and `--seed` to reproduce a trace.

## Run through Flower

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./scripts
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0"
```

The Flower app sends adapter factors through its Message API and applies
simulated outages and delays at the server after each training dispatch.
Logical ticks make the outage trace independent of Ray scheduling. Populate
the upstream source checkout only when you need to inspect or change Flower.

```sh
git submodule update --init flower
```

## Exercise the language-model trainer

```sh
python -m pip install -e './scripts[training]'
python -m fedlora.run --model gpt-neo --ticks 3 --outages none
```

`gpt-neo` uses the locally initialized ~125K model and synthetic token
sequences. `--model tinystories` loads the ~3.746M pretrained model and uses
the same synthetic task. Both reject a total parameter count of 5M or more.
With a local Flower runtime configured to use its preinstalled dependencies,
select either with a config override such as `--run-config 'model="gpt-neo"'`.

The next study milestone is the seeded Dolly-15k partition and centralized
reference. The fixture and synthetic-token metrics are integration checks.
