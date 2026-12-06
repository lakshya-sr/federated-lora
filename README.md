# Federated LoRA

`flower/` pins upstream Flower 1.43.0. The project package lives in `scripts/fedlora/`.

| Directory | Purpose |
| --- | --- |
| `distributed/` | TCP server and client, Flower app entry points, and shared local job setup |
| `aggregation/` | A registry and one module per aggregation method |
| `demos/` | Launchers using the standalone server and client processes |
| `inference/` | Checkpoint loading, generation, and the standalone Chat interface |
| `dashboard_ui/` | Training console, classification demo, and model comparison |
| `classification/` | Tiny incident classifier, synthetic desk data, and TCP demo backend |
| `tests/` | Aggregation, transport, and integration checks |

Custom tasks supply a `Backend` to `distributed.server.serve()` and
`distributed.client.fit()`. The server takes an adapter initializer and
evaluator from the backend. The client gets the server’s task options and
uses its own backend to train each dispatched adapter.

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

### Open the training console

After installing the Flower dependencies above, run from the repository root.

```sh
python -m fedlora.dashboard
```

Open [the local training console](http://127.0.0.1:8765). **Start run**
fine-tunes the full pretrained TinyStories model with federated LoRA on a
prepared Dolly split. Install the training extra and prepare the split using
the instructions below. The console preselects the first prepared split under
`outputs/`. Use **Run settings** to change the split, aggregation method,
precision, transport, and supported device settings. **Stop run** ends the
current Flower run.

**Fixture smoke test** runs the bundled NumPy task through real Flower clients
against a seeded outage schedule. **Live arrivals** runs TinyStories with
actual Flower reply timing and timeouts. Trace mode evaluates server commits,
and live-arrival mode evaluates the beginning and end of the run.

The console hosts one run at a time and starts its own local SuperLink.
The overview shows actual optimizer steps and upload activity. **Inspect merge**
shows the accepted clients, adapter ages, and available policy and influence
measurements. **Run logs** provides downloadable Flower output and telemetry.
Settings and raw run records are stored in `outputs/dashboard/<run-id>/`.
Use `--port` to change the dashboard port or `--output` to change this directory.

### Chat with a model

Start the standalone inference interface and open
[Model inference](http://127.0.0.1:8768/).

```sh
python -m fedlora.inference
python -m fedlora.inference --checkpoint outputs/lan/global-adapter.npz
```

The inference process serves the pretrained model, discovers checkpoints
under `outputs/dashboard/`, and accepts an explicit checkpoint path.
The training dashboard also has a **Chat** tab using the same inference
code and controls.

Open **Chat** in the dashboard. The default **TinyStories · pretrained**
choice generates a story continuation after the full model loads. With
the optional training dependencies installed, inference runs locally on CPU
and streams text as it is generated. You can control the token limit and
temperature, send follow-ups, and stop a response.

Open **Inference log** in Chat to see model discovery, checkpoint loading,
and generation diagnostics. These also go to the terminal and to
`outputs/dashboard/chat.log` under the default output directory. The log
records model identifiers, timing, token counts, and errors. It omits
prompts and generated replies.

Restart the dashboard process after updating the code so the browser and
backend use the same version. If a previous process still holds the port,
stop it or launch the updated dashboard with `--port 8766`.

Completed dashboard runs with at least one TinyStories server commit
save `global-adapter.npz` beside their other run records. Use **Chat with
adapter** on the run overview or select a saved checkpoint in Chat.

Saved adapters default to **Story continuation** and **25% adapter strength**.
The strength scales the saved LoRA update during inference. **Dolly instruction**
applies the instruction template used during training. Training evaluation
loads the full adapter. Chat records prompt format and strength in the
inference log.

### Receive live Flower replies

The default `transport-mode="trace"` replays the seeded outage and delay
schedule. Use `transport-mode="live"` with compact or dense SVD to keep
training messages outstanding across model updates. Live mode uses actual
reply arrivals and timeouts. The five nodes must register at startup.

```sh
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0 init-args-num-cpus=3" \
  --run-config 'transport-mode="live" ticks=1 live-buffer-wait=0.6 live-reply-delay=4.0 max-staleness=4'
```

The optional demo delay holds each ClientApp reply after training for its
profile's delay multiplier times `live-reply-delay` seconds. Set it to zero
for ordinary live runs. `ticks` sets the attempt budget per node.
`live-reply-timeout` sets the message TTL and server deadline in seconds.
Each poll checks whether the buffer has reached `buffer-size` or whether
`live-buffer-wait` seconds have elapsed after the first buffered reply. A reply
with a dispatch version more than `max-staleness` versions behind expires.
The final commit drains any remaining accepted replies.

Live JSON events include dispatch and receipt versions, accepted ages,
policy weights, and adapter payload bytes. A result with
`dispatch_version < server_version` arrived after an intervening commit.
The corresponding commit records its staleness factor. Initial and final
events include evaluation metrics.

## Run independent clients over TCP

Install the project in the Python environment on the server and each client.
The socket server and clients use TCP on loopback and on a LAN. The existing
dashboard launches the five-client Flower simulation.

Start a server, then start the seeded client launcher in another terminal.

```sh
python -m fedlora.distributed.server --port 5100
python -m fedlora.demos.random_clients --port 5100 --count 3 --seed 17
```

The launcher creates independent client processes with different ranks,
local steps, example counts, and reply delays. Omit `--count` for a seeded
choice of three to five clients, or set it to a specific number. Set
`--dropout-rate 0.3` to omit some uploads. The server waits for at least
`--min-clients`, collects more registrations during `--join-window`, and
uses that roster for the run. `--ticks` controls the per-client attempt budget
for compact/dense SVD or the round count for the round-based methods.

To run on separate machines, bind the server to its LAN interface or
`0.0.0.0` and pass the server's LAN IP on each client. Use a unique device ID
for each client.

```sh
# Server host
python -m fedlora.distributed.server --listen 0.0.0.0 --port 5100 --min-clients 3 --events outputs/lan/events.jsonl

# First client host, with the server's IP substituted
python -m fedlora.distributed.client --host 192.168.1.20 --port 5100 --id laptop-a --rank 4 --steps 2
```

Start two more clients with their own IDs. The LAN transport is plain TCP.
Use it on a trusted network. Optionally set the same `FEDLORA_SOCKET_TOKEN`
environment variable on the server and all clients. Use `--reply-timeout`
to set how long the server waits for an update. A client retries interrupted
TCP requests. Set `--session-file` on persistent devices to retain the
same session across a process restart during a run.

### Train TinyStories with separate shards

For the public benchmark, export client training shards and a separate
server holdout from a prepared Dolly split.

```sh
python -m fedlora.distributed.data --dataset-dir outputs/dolly-seed17 --clients 3 --output outputs/lan-shards
```

Put only `validation.jsonl` on the server and give each client its own
`client-*.jsonl` on its local filesystem. The example below uses those names
in each process's working directory. Install the training extra and cache
the TinyStories weights and tokenizer on each host.

```sh
python -m fedlora.distributed.server --listen 0.0.0.0 --port 5100 --min-clients 3 \
  --model tinystories --validation-file validation.jsonl --example-cap 3000 \
  --checkpoint outputs/lan/global-adapter.npz --events outputs/lan/events.jsonl
python -m fedlora.distributed.client --host 192.168.1.20 --port 5100 --id laptop-a \
  --train-file client-001.jsonl --rank 4 --steps 2
```

For a single-host test with text shards, run
`python -m fedlora.demos.random_clients --count 3 --shards outputs/lan-shards`
against a server using `--model tinystories`. Each worker reads only its
assigned training file. Socket messages carry LoRA matrices, device and job
metadata, and progress. Checkpoints and validation metrics are written by the
server.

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

### Vary frozen-weight precision by client

```sh
python -m pip install -e './scripts[training,low-precision]'
python -m fedlora.run --model gpt-neo --precision-profile mixed --ticks 2 --outages none
```

The default `fp32` profile uses FP32 throughout. With `fp16`, all five
clients store frozen base weights in FP16. With `mixed`, clients 0–2 use
FP16 and clients 3–4 use bitsandbytes NF4 for their frozen linear weights.
The NF4 clients keep embeddings, the tied language-model head, biases,
and normalization parameters in FP16. LoRA factors and server evaluation
stay in FP32. The server uses the same aggregation numerics for every
profile. [bitsandbytes NF4 documentation](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit)

For Flower, pass `--run-config 'model="gpt-neo" precision-profile="mixed"'`
to the five-node command. The initial record lists each client's precision.
Low-precision training rows show frozen parameter bytes by client. The byte
counts cover stored parameter tensors and exclude quantization metadata,
activations, optimizer state, and runtime overhead. Each job loads the base
checkpoint before applying the client's precision profile.

## Run the Dolly-15k comparison

Activate the project environment and install the training extra first. Set
`HF_HOME` to a writable cache directory if needed. The first TinyStories run
fetches the pinned checkpoint and tokenizer.

```sh
export HF_HOME="$PWD/outputs/hf-cache"
python -m fedlora.dolly --output outputs/dolly-seed17 --seed 17
mkdir -p outputs/dolly-pilot

for method in central fedit compact; do
  python -m fedlora.run --model tinystories --method "$method" \
    --dataset-dir outputs/dolly-seed17 --seed 17 --outages none \
    --ticks 4 --max-length 64 --eval-max-examples 8 --example-cap 3000 \
    > "outputs/dolly-pilot/seed17-$method.jsonl"
done
```

Pass `--source /path/to/databricks-dolly-15k.jsonl` to prepare an existing
dataset download. Preparation keeps one row per instruction and context,
reserves a category-stratified global holdout, and allocates the remaining
rows to clients with both size quotas and Dirichlet category preferences.
The output directory contains the JSONL file and its checksummed split manifest.
Repeat both commands with different split and run seeds for a multi-seed study.

Generate mean and sample standard deviation across completed runs with the
report extra installed. The report uses model update versions shared by every
requested seed within each method.

```sh
python -m pip install -e './scripts[report]'
python -m fedlora.report outputs/dolly-pilot --seeds 17 23 41
```

The centralized reference pools the five training partitions and uses rank 8
and 19 optimizer steps per tick by default. The FedIT-style reference also uses
rank 8. Compact SVD uses a rank-16 server adapter and heterogeneous client ranks.
All methods minimize response-token loss and evaluate the same held-out
examples per split. Each JSONL row logs the input and supervised tokens computed
on that tick, when training occurred. Evaluation rows report global,
per-client, and worst-client perplexity. The example command samples eight
held-out examples per split for a pilot. Use `--eval-max-examples 0` for
full holdout evaluation.

### Run the round-based aggregation baselines

The same runner also accepts `ffa-lora`, `flora`, and `flexlora`. These
methods aggregate the available replies once per round.

| Method | Training and aggregation |
| --- | --- |
| FFA-LoRA | Uses a fixed rank of 8. Every client freezes the same seeded A. Flower sends only the B tensors in either direction and checks the shared A fingerprint before training. [Paper](https://arxiv.org/abs/2403.12313) |
| FLoRA | Merges the accumulated backbone update and trains a freshly initialized local adapter at each client's rank. The server stacks weighted factors. Once the cumulative stack exceeds the smaller layer dimension, it folds the exact sum into a bounded checkpoint. The stateless Flower messages carry this cumulative checkpoint, so their byte counts reflect this transport. [Paper](https://arxiv.org/abs/2409.05976) |
| FlexLoRA | Reconstructs and averages the absolute client adapters, runs one dense SVD per layer, and retains the leading directions for each client's rank. [Paper](https://arxiv.org/abs/2402.11505) |

All methods use PEFT scaling of 1. The synchronous references use client
example counts for aggregation weights. Their JSONL rows include upload and
download tensor bytes for the new methods, excluding Flower framing. The
FLoRA parameter guard counts incoming frozen factors alongside the local
model before merging them.

```sh
for seed in 17 23 41; do
  for method in ffa-lora flora flexlora; do
    python -m fedlora.run --model tinystories --method "$method" \
      --dataset-dir "outputs/dolly-seed$seed" --seed "$seed" --outages none \
      --ticks 4 --max-length 64 --eval-max-examples 8 \
      > "outputs/dolly-pilot/seed$seed-$method.jsonl"
  done
done

python -m fedlora.report outputs/dolly-pilot --seeds 17 23 41 \
  --methods central fedit ffa-lora flora flexlora compact
```

For a five-client Flower run, add the same method name to the trace
configuration, for example `--run-config 'method="flora" ticks=2 outages="none"'`.

For the Flower run, launch the local runtime with the training dependencies
already installed and an absolute dataset directory visible to all five workers.

```sh
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0" \
  --run-config "model=\"tinystories\" dataset-dir=\"$PWD/outputs/dolly-seed17\" ticks=4 max-length=64 eval-max-examples=8 example-cap=3000 outages=\"none\""
```

## Reproduce the matched full-holdout study

Install the training and report extras and prepare Dolly splits for seeds 17,
23, and 41.

```sh
python -m fedlora.matched_study --output outputs/matched-fp32
python -m fedlora.matched_report outputs/matched-fp32
```

The default study runs eight training ticks per seed. It compares centralized
LoRA with FedIT-style averaging, FFA-LoRA, FLoRA, FlexLoRA, and the buffered
compact-SVD server. Federated methods use the same local step schedule and
seeded upload-loss trace at 0% and 30% capability-correlated dropout. The
round-based references retain their synchronous aggregation. The buffered
method processes delayed uploads and then drains outstanding updates.

The study uses `tinystories-2k`, which keeps the first and last blocks of a
pinned TinyStories checkpoint, its first 2,048 GPT-2 BPE tokens, and its
original end-of-text token. The smaller
vocabulary retains all byte tokens and the matching pretrained embedding
rows. Each experiment uses one tokenizer across every arm. It evaluates
24 examples per split after each tick at context length 48 and evaluates
the complete global and client holdouts at initialization and after training. The convergence
target is a 0.10-nat improvement on the global checkpoint subset.

The rank-spread cases use flat ranks (8, 8, 8, 8, 8) and wide ranks
(2, 16, 16, 2, 4). Both layouts sum to 40 and use 152 rank-steps per tick.
The experimental padded FedIT-style reference aligns factor slots by prefix
during dispatch and averages with zero padding. These cases run at zero
dropout to isolate the rank assignment.

Finished traces are written atomically. Repeat the study command to resume.
For parallel workers, use the same output directory and pass disjoint
`--only-seeds` selections. The report checks split hashes, upload-loss traces,
and full validation counts before producing the results table and charts.

```sh
python -m fedlora.system_profile --model tinystories-2k --max-length 48 \
  --dataset-dir outputs/dolly-seed17 --output outputs/matched-fp32/system-profile.json
```

### Reproduce the full-holdout server ablations

```sh
python -m fedlora.policy_study --output outputs/policy-ablation
python -m fedlora.policy_report outputs/policy-ablation
```

These commands use the completed matched study as the reference. For each
seed, they rerun compact SVD under 30% capability-correlated dropout and
disable capping, clipping, and staleness discounting one at a time. The
report verifies the reference holdout scores, per-tick training token
counts, accepted and dropped uploads, and logged policy coefficients.
It reports full-holdout perplexity and cumulative leave-one-out influence.

### Select and stress-test a clipping bound

```sh
python -m fedlora.clip_study --output outputs/clipping-study --phase tune
python -m fedlora.clip_study --output outputs/clipping-study --phase stress
python -m fedlora.clip_report outputs/clipping-study
```

The tuning phase runs bounds 1.0 and 2.0 at 30% capability-correlated
dropout and reuses the 0.5 and clipping-off policy-ablation traces. It
selects the finite bound with the lowest mean worst-client perplexity
among candidates whose mean influence Gini is at most 0.02 above the 0.5
reference. The stress phase records that selection before running it and
0.5 at 50% dropout. It uses independent outage seeds on the same Dolly
splits. The runner verifies the split hashes and settings and can resume
finished traces or exact local training batches.

To refine the selection, pass the completed original clipping study.

```sh
python -m fedlora.clip_study --prior outputs/clipping-study --output outputs/clipping-refinement --phase tune
python -m fedlora.clip_study --prior outputs/clipping-study --output outputs/clipping-refinement --phase stress
python -m fedlora.clip_report outputs/clipping-refinement --prior outputs/clipping-study
```

The refinement compares bounds 0.75 and 0.875 with the 0.5 reference at
30% dropout. It reuses the 1.0 tuning trace for context and applies a
stricter Gini allowance of 0.015 for selection. The 50% stress phase locks
the selection, tests both 0.5 and 1.0 as controls, and uses a fresh set of
outage seeds. Its Gini allowance is 0.020.

### Confirm bound 0.75 across fresh dropout schedules

```sh
python -m fedlora.clip_confirmation --output outputs/clipping-confirmation
python -m fedlora.clip_confirmation_report outputs/clipping-confirmation
```

The confirmation locks 0.75 against 0.5 before training. Each Dolly
split uses two fresh 50% capability-correlated dropout schedules, and
each schedule runs both bounds. The report applies the 0.020 allowance
to the mean paired increase in influence Gini and shows the individual
schedules. It averages the two schedules within each split before
computing the mean and sample SD across splits. To run the schedules
in separate workers, pass `--replicate 1` or `--replicate 2`.

### Reproduce the matched mixed-precision study

```sh
python -m pip install -e './scripts[training,low-precision,report]'
python -m fedlora.precision_study --output outputs/matched-precision
python -m fedlora.precision_study --suite baselines --output outputs/matched-precision/baselines
python -m fedlora.precision_cost --output outputs/matched-precision/client-cost.json
python -m fedlora.precision_report outputs/matched-precision
```

The study combines the FP32 compact-SVD traces from `outputs/matched-fp32`
with new FP16 and mixed FP16/NF4 runs on the same seeds. It uses the same
ranks, local training budget, and 0% and 30% capability-correlated upload
loss schedules. Final perplexity uses the complete holdouts with FP32
server evaluation. Finished training traces and individual cost
measurements resume when the commands are repeated.

Incomplete training traces reuse completed local batches when the
dispatched adapters, model settings, trainer implementation, and package
versions match.

Run the cost command after the training workers finish. By default it uses
the first matched split and repeats the same local job three times in a
fresh single-threaded process for each client and applicable precision.
The report shows median training time, process peak RSS, and frozen
parameter storage measured separately.

The baseline suite also runs FedIT, FFA-LoRA, FLoRA, and FlexLoRA under
mixed precision and the 30% capability-correlated trace. The report compares
all five federated methods to their matched FP32 references.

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

### Incident classification and knowledge transfer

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

## Run the paired dropout pilot

Prepare `outputs/dolly-seed17`, `outputs/dolly-seed23`, and
`outputs/dolly-seed41` with their corresponding split seeds. Install the
training and report extras, then run the study and report commands.

```sh
python -m fedlora.dropout_study --output outputs/dropout-pilot
python -m fedlora.dropout_report outputs/dropout-pilot
```

The pilot uses the compact-SVD server with zero, 30% random, and 30%
capability-correlated dropout. Each ablation switches off just one of capping,
clipping, and staleness discounting on the capability-correlated trace. The
reference caps weights at 3,000 examples and clips each client delta at a
Frobenius norm of 0.5 across layers. All conditions train every scheduled job
and apply dropout to the upload. At the default four ticks, the two 30%
schedules each lose exactly six of 20 scheduled uploads per seed. Dropout
and delivery times use logical ticks.

The runner evaluates at initialization and after the final buffer drain.
It records the split manifest checksums and settings. Repeating the command
with the same settings resumes from the completed JSONL runs. The report
verifies the schedules and summarizes paired perplexity differences, client
drop and acceptance rates, stale and clipped update counts, and effective
weight shares. These weight shares describe the aggregation coefficients;
leave-one-out influence requires evaluating how each omission changes the
global adapter.

## Run the dropout rate sweep

```sh
python -m fedlora.dropout_study --sweep --output outputs/dropout-sweep
python -m fedlora.dropout_sweep_report outputs/dropout-sweep
```

The sweep pairs each seed's zero-dropout run with random, bursty, and
capability-correlated upload loss at 10%, 30%, and 50%. At four ticks with
five clients, the three rates drop 2, 6, and 10 uploads respectively. Bursty
loss samples consecutive ticks for one client at a time, up to three per
burst. The report includes paired perplexity changes, per-client upload
loss and acceptance, and uploaded adapter bytes. The default validation uses
eight held-out examples per split, so the plotted changes describe a short
pilot.

To reuse matching runs, pass `--reuse outputs/dropout-pilot`. The runner checks
the run configuration, evaluation settings, split manifest checksum, and
observed dropout schedule. For independent workers, specify disjoint
`--seeds` and separate output directories. Use one `--reuse` per worker output
to assemble the complete study.

## Measure client influence and system cost

```sh
python -m fedlora.dropout_study --output outputs/influence-pilot \
  --conditions correlated no-cap --measure
python -m fedlora.influence_report outputs/influence-pilot
python -m fedlora.system_profile --dataset-dir outputs/dolly-seed17 \
  --output outputs/system-profile/summary.json
```

`--measure` enables commit measurements in the sequential runner. In Flower,
set `measure=true` in either transport mode. For each accepted client the
server repeats the aggregation with that client's reply omitted and measures
the Frobenius distance between the two published adapters across layers.
The counterfactual recomputes weights and rank truncation. The cumulative
Gini includes all five clients, including those with zero accepted updates.
The aggregation timer covers the published update. Evaluation and the
leave-one-out computations run outside the timer.

The system profiler measures each CPU client in a fresh process and reports
peak process RSS, including the Python and PyTorch runtime. Its isolated SVD
workers use the same trained replies, server rank, and policy settings for
each pair. They report peak RSS, wall and CPU time, and the size of the
matrix passed to SVD. The default benchmark uses one warm-up and 30 timed
repetitions for each method and cohort.

Pass `--precision-profile fp16` or `--precision-profile mixed` to the study or
the system profiler to compare precision with identical device ranks and
local step budgets.
