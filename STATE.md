# Federated LoRA state and reference

Updated on 14 December 2026. See [AGENTS.md](AGENTS.md) for contributor guidance and [TASKS.md](TASKS.md) for follow-up work.

- [Feature freeze](#feature-freeze), [system map](#system-map), and [verified state](#verified-state)
- [Setup and operation](#setup-and-operation) and [local demos](#run-a-demo)
- [Packaged clients and Android](#packaged-clients-and-android)
- [Reproduce the experiments](#reproduce-the-experiments)
- [Design and research record](#design-and-research-record)

## Feature freeze

The freeze covers the existing simulator, Flower and TCP training, aggregation
methods, TinyStories and MASSIVE demos, browser controls, inference, reports,
and packaging. Changes during the freeze are limited to fixes, usability,
documentation, and verification. New capabilities stay in [TASKS.md](TASKS.md).

The TinyStories LLaMA and Massive dashboards wait for a fresh run status after Start or
Stop. MASSIVE clears connection errors after reconnecting. The TCP client UI
can retry after an unresponsive request and keeps its last valid settings if
a local path cannot be expanded. Chat reports interrupted streams and keeps
failed generations out of subsequent model context.

- All 57 offline regression tests passed with NF4 dependencies and the
  pretrained LLaMA parity bundle. The simulator reached adapter version 8
  and the three-client TCP fixture accepted six uploads and reached version 2.
  [Regression log](outputs/feature-freeze/regression.log) · [TCP events](outputs/feature-freeze/tcp/events.jsonl)
- Five-client Flower trace runs matched the explicit FedIT and FlexLoRA
  controls. The live synthetic GPT-Neo run used both Dense and Compact SVD
  and accepted stale replies. The browser started TinyStories 2K and LLaMA
  15M runs and confirmed their published checkpoints.
  [Trace comparison](outputs/feature-freeze/flower-auto/results.json) · [Live browser check](outputs/feature-freeze/flower-live/browser-check.json) · [TinyStories 2K check](outputs/feature-freeze/tinystories-2k/browser-check.json) · [LLaMA check](outputs/feature-freeze/llama/browser-check.json)
- The Massive dashboard recovered from a simulated disconnect, stopped an
  active run, and completed a fresh run with 2,974 official test examples,
  three local controls, and side-by-side predictions. The browser also
  streamed and stopped Chat generation and confirmed a real LLaMA upload
  from the TCP client UI at mobile width. A simulated stream interruption
  confirmed that Chat restores the prompt and discards the failed turn from
  model context.
  [MASSIVE rehearsal](outputs/feature-freeze/massive-rehearsal.log) · [Chart checks](outputs/feature-freeze/massive/massive-browser-check.json) · [Chat and TCP client browser check](outputs/feature-freeze/interfaces-browser-check.json) · [Interrupted stream check](outputs/feature-freeze/chat-recovery.log)
- The Dolly, matched, dropout pilot, and dropout sweep report commands
  regenerated their summaries and plots from copies of the recorded runs.
  [Regenerated reports](outputs/feature-freeze/reports)
- The installed wheel loaded all browser assets. The standalone Linux
  x86-64 executable served the client UI outside the checkout and completed
  a TinyStories TCP training job that the server committed.
  [Wheel check](outputs/feature-freeze/wheel-smoke.log) · [Packaged UI check](outputs/feature-freeze/packaged-client-web.log) · [Packaged training check](outputs/feature-freeze/packaged-client-smoke.log)
- Chat, the dashboard, and the standalone inference and training commands reuse
  a prepared `outputs/hf-cache` Hugging Face cache when `HF_HOME` is unset, so
  cached offline runs need no extra environment variable. [Cache selection](scripts/fedlora/local_cache.py)

Hosted desktop builds and native ARM64 Android verification remain open.
The hosted matrix requires a Git remote, and the Android check needs a
physical phone with Termux and a compatible Tokenizers build.

## System map

| Area | Where to start |
| --- | --- |
| Distributed training | [`distributed/`](scripts/fedlora/distributed) contains independent TCP server and client commands, the Flower apps, and local job preparation. [`live.py`](scripts/fedlora/live.py) schedules buffered live updates and [`simulation.py`](scripts/fedlora/simulation.py) handles seeded traces and versioned commits. |
| Aggregation | [`aggregation/`](scripts/fedlora/aggregation) contains the registry and per-method implementations. The buffered server supports clipping, example caps, staleness discounts, and exact client influence diagnostics. [`aggregation_study.py`](scripts/fedlora/aggregation_study.py) benchmarks every method across shared conditions and writes charts. |
| Demos | [`demos/`](scripts/fedlora/demos) contains TinyStories and MASSIVE intent classification workflows and their launchers. The NumPy fixture and synthetic GPT-Neo support fast local checks. |
| Browser and inference | [`dashboard.py`](scripts/fedlora/dashboard.py) controls the server. [`server.py`](scripts/fedlora/server.py) starts the console with a prefilled remote TCP port. [`client_web.py`](scripts/fedlora/distributed/client_web.py) controls a TCP client from a local browser. [`inference/`](scripts/fedlora/inference) contains checkpoint loading, inference, and Chat tools. |
| Release | [`scripts/client_binary/`](scripts/client_binary) contains desktop CPU packaging and Linux ARM64 cross-builds. See [Android setup](#run-the-arm64-client-on-android-with-termux) for the source client. [GitHub Actions workflows](.github/workflows) configure the regression and binary jobs. |

The pinned Flower submodule is `4f9be0f` and the package uses Flower 1.43.0. The entry points, installation instructions, and historical benchmark results are documented here.

## Verified state

- **Regression suite.** All 55 tests passed locally with optional NF4 dependencies and the exported pretrained LLaMA bundle. Coverage includes Flower Auto, TCP uploads through the client UI, and dashboard model and aggregation settings. [Regression log](outputs/stability/dashboard-models/tests.log)
- **Dashboard model selection.** A five-client TinyStories LLaMA 15M run launched from the overview with FedIT completed one round and published adapter version 1 in NPZ and GGUF. A five-client TinyStories 2K run launched with FlexLoRA saved its NPZ checkpoint and displayed validation. [LLaMA browser check](outputs/stability/dashboard-models/browser-check.json) · [TinyStories 2K browser check](outputs/stability/dashboard-models/tinystories-2k/browser-check.json)
- **Training graphs.** TinyStories completed a two-round Flower run, and MASSIVE completed a one-round TCP run. The browser checks verified validation curves, progress from client events, metric and device filters, keyboard inspection, and the narrow-screen layout. [TinyStories browser check](outputs/stability/training-dashboards/tinystories-browser-check.json) · [MASSIVE browser check](outputs/stability/training-dashboards/massive-browser-check.json)
- **Flower Auto.** Real five-node trace runs matched explicit FedIT and FlexLoRA controls on final fixture error, accepted cohorts, and uploaded bytes. The live dashboard run on the synthetic GPT-Neo workload committed first with Dense SVD and then twice with Compact SVD. The two later commits accepted stale replies with the existing discounts. [Fixture results](outputs/flower-auto/results.json) · [Dashboard verification](outputs/flower-auto/browser/browser-check.json)
- **Massive dashboard.** Headless Chrome stopped an active run, then completed a three-client, one-round run from cached assets. The server saved adapter version 1, the exported results covered all 2,974 official test examples and three local-only controls, and the browser displayed baseline and shared-adapter predictions. The built Python wheel includes the dedicated dashboard assets. [Results](outputs/stability/massive-dashboard-update/results.json) · [Events](outputs/stability/massive-dashboard-update/events.jsonl)
- **Pretrained LLaMA clients.** The FP32 `stories-llama` profile trains Q and V LoRA factors on a frozen pretrained TinyStories LLaMA 15M. TCP and Flower publish NPZ and GGUF adapters directly from NumPy. The two-client TCP benchmark on an Intel Core i3-3217U used a prepared base bundle, two rank-8 clients, two local steps, and two FedIT rounds. Median time to the final adapter fell from 20.41 s with a converter subprocess per version to 9.97 s with a shared process and 4.95 s with the direct writer. The final GGUF write took 17 ms from aggregation start. Both adapter versions matched the reference byte for byte and loaded in llama.cpp. [Direct exporter benchmark](outputs/application-profile/DIRECT_GGUF.md)
- **LLaMA TCP client profile.** In three loopback runs with the same rank-8, two-step workload, median launch to first acknowledged upload was 2.46 s across six client processes. CLI imports and Dolly shard parsing took about 1.00 s combined. The isolated two-step job took 0.514 s, with about 56% in the transformer and 41% in vocabulary projection, softmax, and loss. Loopback upload RPCs took 2–3 ms. Median client peak RSS was 155 MiB. [Client profile and samples](outputs/client-profile/README.md)
- **TinyStories GPT-Neo demo performance.** The demo uses supervised-token vocabulary projection, bounded length-aware evaluation batches, and client model reuse with a fresh optimizer per job. Optional diagnostics run off the publish path, and compact aggregation uses dense SVD when the reduced core reaches the layer size. On the measured x86-64 CPU, rank-2 warm job median fell from 1.02 s to 0.46 s, full holdout evaluation from 359 s to 207 s, and the two-client TCP run from 55.5 s to 37.8 s. Both TCP runs accepted all six updates. [Baseline](outputs/performance-profile/PERFORMANCE_PLAN.md) · [Stage comparison](outputs/tinystories-performance/stage-comparison.json) · [Optimized TCP trace](outputs/tinystories-performance/tcp-timeline.json)
- **TinyStories GPT-Neo cold start.** TCP and Flower dispatch version 0 as soon as its adapter is ready and evaluate it during finalization. On the x86-64 CPU, median time to first commit fell from 24.2 s to 23.1 s on TCP and from 61.8 s to 51.1 s in Flower trace. Server peak RSS rose from 557 to 558 MiB and 798 to 806 MiB, respectively. The paired runs had identical sampled validation metrics, accepted updates, and checkpoint arrays. Warm latency and time to final validation increased. A separate Flower live run committed all 15 replies and saved version 5. [Cold-start benchmark](outputs/cold-start/README.md)
- **Research results.** In the matched FP32 Dolly study, fixed-rank FedIT had the lowest final perplexity among federated methods. Under wide ranks, compact SVD's global perplexity rose 2.7% against its flat-rank run, compared with 53.9% for padded factor averaging. In the three-seed MASSIVE comparison, accuracy rose from 64.35% to 68.24% and the shared adapter beat local-only models on unseen intents in all nine device–seed comparisons. [Dolly results](outputs/matched-fp32/results.md), [MASSIVE results](#bert-tiny-on-amazon-massive)
- **Aggregation benchmark.** A three-seed, eight-tick fixture run covered all seven methods across seven shared conditions, including mixed ranks for the five methods that support them, and wrote five charts, [the report](outputs/aggregation-benchmark/results.md), and raw run rows. [Summary metrics](outputs/aggregation-benchmark/summary.json)
- **Dashboard-controlled TCP server.** The TCP server now uses one dynamic listener. Dashboard-launched simulated clients and remote network clients join the same `0.0.0.0` endpoint; clients can register after a local client has already trained, and the run remains active until **Stop server**. Clients without a local training file request a shard from the server's `client-*.jsonl` dataset directory. `python -m fedlora.server --port 5100` opens this view, and `--demo tinystories` and `--demo massive` select the starting dashboard. The default TCP model remains **TinyStories LLaMA 15M**, with prepared validation, dataset, and LLaMA paths prefilled. [Dynamic run](outputs/remote-tcp-dashboard/dynamic-run-check.json) · [Final default run](outputs/remote-tcp-dashboard/final-state.json) · [Browser check](outputs/remote-tcp-dashboard/browser-check.json) · [Demo check](outputs/remote-tcp-dashboard/demo-check.json) · [Default model check](outputs/remote-tcp-dashboard/default-model-check.json) · [Default run check](outputs/remote-tcp-dashboard/default-run-check.json)
- **Client web UI.** The local browser panel configures, starts, and stops the TCP client and shows optimizer progress and acknowledged uploads. Desktop and mobile-size Chromium checks covered a real LLaMA upload and stopping a reconnect attempt. The previous 56.10 MiB Linux ARM64 build completed a rank-8 FP32 step at context 16 in emulated Debian 13. The server accepted the 216 KiB upload and published version 1 in NPZ and GGUF. [Client controls](#control-a-client-in-the-browser) · [ARM64 verification](outputs/client-web-verification/arm-verified/client-status.json)
- **Android deployment.** The project targets the `stories-llama` TCP client from source in native Termux. The remaining dependencies to verify are the Termux Python version and a Bionic-compatible Tokenizers build. A physical-phone upload is pending. An x86-64 Linux source run verified the NumPy fixture and a real rank-8, context-16 LLaMA upload through the web UI. The server published version 1 in NPZ and GGUF. [Native Termux setup](#run-the-arm64-client-on-android-with-termux) · [Source run](outputs/client-web-verification/native-source-check/llama-client-status.json)
- **Generated evidence.** `outputs/` holds local caches, benchmark traces, checkpoints, verification records, and the feature-freeze Linux x86-64 executable. Git ignores this directory. Desktop and Linux packaging recipes can regenerate builds.

## Setup and operation

For a fresh checkout, use the [pinned CPU environment](AGENTS.md#reproduce-the-cpu-demo-environment) or install only the dependencies needed for the workload below.

Custom tasks supply a `Backend` to `distributed.server.serve()` and
`distributed.client.fit()`. The server takes an adapter initializer and
evaluator from the backend. The client gets the server’s task options and
uses its own backend to train each dispatched adapter.

### Run the five-client smoke test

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

### Run through Flower

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./scripts
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0"
```

The Flower app sends adapter factors through its Message API. In trace mode,
logical ticks keep the simulated outage schedule independent of Ray scheduling.
Populate the upstream source checkout when you need to inspect or change Flower.

```sh
git submodule update --init flower
```

#### Automatic aggregation in Flower

Set `method="auto"` in Flower's run configuration or choose **Auto** under
**Next run → Aggregation** in the TinyStories LLaMA dashboard. For a five-client
fixture run in trace mode, use:

```sh
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0" \
  --run-config 'model="fixture" method="auto" transport-mode="trace" device-ranks="8,8,8,8,8"'
```

In trace mode Auto chooses FedIT when the full roster uses rank 8 and
FlexLoRA for other rank layouts. The selection stays fixed through the run,
including rounds with missing replies. Live mode uses buffered, versioned
SVD. At each commit it uses Compact SVD for a layer when its stacked rank
is below two-thirds of the smaller layer dimension, and Dense SVD otherwise.
Both solvers use the same accepted replies, clipping, and staleness discounts.
The cutoff is a heuristic based on [single-threaded CPU measurements](outputs/flower-auto/svd-cutoff.json).

For live mode, set `transport-mode="live" outages="none"` in the run config.
The `aggregation-selection` event gives the chosen method, configured ranks,
and reason. Live commits include `svd_solver_layers`, `accepted_ranks`, and
`aggregation_seconds`. The dashboard shows the selected method and the
latest commit's solvers. `compact` remains the default.

#### Open the training console

After installing the Flower dependencies above, run from the repository root.

```sh
python -m fedlora.dashboard
```

Open [the local training console](http://127.0.0.1:8765). The **Next run** controls
set the model, aggregation method, and execution mode directly in TinyStories LLaMA.
The default model is **TinyStories LLaMA 15M**. The model menu also includes
pretrained TinyStories GPT-Neo 3.75M, TinyStories 2K, and both smoke-test
models. The console preselects the first prepared Dolly split under `outputs/`.
Use **Advanced settings** to change the split, precision, sequence length, or
device profiles. **Start run** launches the five local Flower clients.
**Stop run** ends the current Flower run.

TinyStories LLaMA 15M uses FP32. The dashboard prefills the pretrained source
and exported bundle when it finds sibling `hf/` and `bundle/` directories under
one output folder. It publishes each run's adapters in its own `adapters/`
directory, shown in the aggregation panel. See the
[bundle preparation guide](#pretrained-tinystories-llama-on-lightweight-clients).

The **Fixture smoke test** preset selects the bundled NumPy task and seeded
outage settings. Choose an execution mode under **Next run**.

| Execution | What it controls |
| --- | --- |
| **Seeded trace** | Flower runs real client jobs in batches and applies seeded upload loss. Buffered methods use logical ticks for reply delays. The same settings and seed reproduce the outage schedule. The dashboard reports validation at server commits. |
| **Live arrivals** | The server accepts replies as they arrive. A fast client can start another job as soon as it is eligible. Replies from older adapter versions can be discounted or expire. The dashboard reports baseline and final validation. Choose Auto, Compact SVD, or Dense SVD. |

The full TinyStories demo applies the vocabulary projection only at supervised
positions during Dolly training and evaluation. A worker reuses its loaded
model across matching jobs and creates a fresh optimizer for each job. The
TinyStories TCP and Flower demos dispatch version 0 as soon as the adapter
is ready. During finalization they publish its metrics in a version-0
`validation` event. Trace previews report the adapter version they
evaluated, and the run evaluates the final adapter after any preview finishes.

To profile startup on Linux, create an empty JSONL file and set
`FEDLORA_STARTUP_PROFILE` to its absolute path before launching the server
and clients or the Flower runtime. Each process appends its model import,
model build, training, or evaluation timings and its peak RSS at those points.

The console hosts one run at a time and starts its own local SuperLink.
The overview plots evaluation by adapter version and cumulative optimizer
steps, uploads, or upload volume by time since the first client started
training. The validation chart offers
perplexity and loss for language models, including device series for Dolly
runs. The progress chart can show all devices or a single device. Hover over
a chart or focus it and use the arrow keys, Home, or End to inspect samples.
**Inspect merge** shows accepted clients, adapter ages, and available policy
and influence measurements. **Run logs** provides downloadable Flower output
and telemetry.
Settings and raw run records are stored in `outputs/dashboard/<run-id>/`.
Use `--port` to change the dashboard port or `--output` to change this directory.

#### Start TCP training from the dashboard

Launch the dashboard-controlled TCP server with the port remote clients will
use:

```sh
python -m fedlora.server --port 5100
```

The command opens the console on the **TCP server** view with port 5100
prefilled. Open
[http://127.0.0.1:8765/#local-tcp](http://127.0.0.1:8765/#local-tcp), configure
the model, validation data, aggregation method, and LLaMA paths, then click
**Start server**. The server binds to `0.0.0.0:5100`. The dashboard launches the
configured local simulated clients and remote network clients can connect to the
same address at any time. The server treats every connection the same. New
clients participate in subsequent rounds or buffered dispatches. While the
server is active, the **Add simulated client** action launches another local
client with the default profile into the same run. The run stays active until
**Stop server** is clicked; there is no expected-client count.
The console and TCP server start with only the base Python and NumPy
dependencies; the fixture runs in that environment. Flower runs require the
Flower runtime, and TinyStories LLaMA needs its tokenizer and model assets. Use
`--dashboard-port` if port 8765 is occupied.

Pass `--demo massive` to open the **Massive** dashboard instead. The default
`--demo tinystories` opens the **TinyStories LLaMA** TCP server view with
TinyStories LLaMA 15M as the default model. GPT-Neo remains a model option
inside the TinyStories LLaMA view; it is not a `--demo` value.

The default model is TinyStories LLaMA 15M; **Linear LoRA fixture** remains
available for fast download-free runs. Add or remove local clients in **Client
roster** and edit their IDs, ranks, steps, precision, reply delays, and upload
dropout. A client whose **Jobs per client** budget is exhausted remains
connected but receives no more work. FedIT and FFA-LoRA use rank 8 for every
client. Under **Advanced server settings**, port `0` lets the OS choose an
available port.

For pretrained TinyStories, enter a validation JSONL on the server machine. For
TinyStories LLaMA, also enter the source and exported bundle directories on the
server. When prepared assets exist, the dashboard prefills the first
`outputs/**/validation.jsonl`, the first directory containing
`client-*.jsonl` shards, and a prepared sibling `hf/` and `bundle/` pair. In
this checkout the default validation file and dataset directory are
`outputs/cold-start/shards/validation.jsonl` and `outputs/cold-start/shards`.
Clients may bring their own `--train-file`. If a client connects without one, it
requests a shard from the dataset directory; the server serves the available
`client-*.jsonl` files in rotation. Remote clients still need a copy of the
LLaMA bundle. Paths refer to the machine running the server or dashboard and can
be relative to the repository root. Select **Stop server** to stop training and
save the active run's artifacts.

The lower-level `fedlora.distributed.server` CLI exposes the same behavior with
`--dynamic` and `--dataset-dir` for scripted runs. It keeps accepting clients
and stops each client after `--ticks` jobs until the server receives an interrupt.

The **Client progress** table shows each device's latest job and uploads.
The run writes `config.json`, `events.jsonl`, and `tcp.log` under
`outputs/dashboard/local-tcp/<run-id>/` by default. TinyStories saves its
checkpoint there, and LLaMA publishes NPZ and GGUF files in `adapters/`.
Download the configuration and events from the run view. The lower-level
`fedlora.distributed.server` CLI remains available for scripted runs.

A live dashboard run started two simulated clients that requested their
training shards from the server's dataset directory. A separate client on the
LAN address registered after version 1, uploaded an update, left, and the server
committed version 2. The run remained active until it was stopped. A later
default-settings LLaMA run completed two jobs for each of two simulated clients
(version 2) and remained active; **Add simulated client** was available during
the run. Earlier browser checks covered three different local client profiles,
downloads, the 390-pixel-wide layout, and one-job runs for synthetic GPT-Neo,
pretrained TinyStories, and LLaMA with the expected checkpoint and adapter files.
[Dynamic run](outputs/remote-tcp-dashboard/dynamic-run-check.json) · [Final default run](outputs/remote-tcp-dashboard/final-state.json) · [Browser verification](outputs/local-tcp-dashboard/browser-check.json) · [Model verification](outputs/local-tcp-dashboard/models/verification.json)

#### Chat with a model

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
stop it or launch the updated dashboard with `--port 8770`.

Completed TinyStories GPT-Neo 3.75M runs with a server commit save
`global-adapter.npz` beside their other run records. Load it with **Chat with
adapter** or select it in Chat. TinyStories 2K also saves an NPZ checkpoint.
For LLaMA 15M, use the [published NPZ and GGUF adapters](#pretrained-tinystories-llama-on-lightweight-clients).

Saved adapters default to **Story continuation** and **25% adapter strength**.
The strength scales the saved LoRA update during inference. **Dolly instruction**
applies the instruction template used during training. Training evaluation
loads the full adapter. Chat records prompt format and strength in the
inference log.

#### Receive live Flower replies

The default `transport-mode="trace"` replays the seeded outage and delay
schedule. Use `transport-mode="live"` with Auto, Compact SVD, or Dense SVD to keep
training messages outstanding across model updates. Live mode uses actual
reply arrivals and timeouts. The five nodes must register at startup.

```sh
flwr run ./scripts --stream \
  --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0 init-args-num-cpus=3" \
  --run-config 'transport-mode="live" outages="none" ticks=1 live-buffer-wait=0.6 live-reply-delay=4.0 max-staleness=4'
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

### Run independent clients over TCP

The socket server and clients use TCP on loopback and on a LAN. For the
fixture, use the [NumPy quick-start environment](README.md#quick-start).
The dashboard's Flower run starts its own local Flower workers.

From the repository root, start a fixture server in one terminal and the
seeded launcher in another.

```sh
# Terminal 1
PYTHONPATH=scripts python -m fedlora.distributed.server --model fixture \
  --port 5100 --min-clients 3 --max-clients 3 --ticks 2

# Terminal 2
PYTHONPATH=scripts python -m fedlora.demos.random_clients --port 5100 --count 3 --seed 17
```

The launcher creates independent client processes with different ranks,
local steps, example counts, and reply delays. Omit `--count` for a seeded
choice of three to five clients, or set it to a specific number. Set
`--dropout-rate 0.3` to omit some uploads. The server waits for at least
`--min-clients`, collects more registrations during `--join-window`, and
uses that roster for the run. `--ticks` controls the per-client attempt budget
for compact/dense SVD or the round count for the round-based methods.
Adjust the client count and both server bounds together. For fixed-rank
methods such as FedIT, start the clients with the required rank explicitly.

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

#### Train TinyStories with separate shards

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

For local GPT-Neo TinyStories with a mixed-rank method, run
`PYTHONPATH=scripts python -m fedlora.demos.random_clients --count 3 --seed 17 --shards outputs/lan-shards`
against the `--model tinystories` server. The launcher selects distinct shards
from the directory. Each worker reads only its
assigned training file. Socket messages carry LoRA matrices, device and job
metadata, and progress. Checkpoints and validation metrics are written by the
server.

### Exercise the language-model trainer

```sh
python -m pip install -e './scripts[training]'
python -m fedlora.run --model gpt-neo --ticks 3 --outages none
```

`gpt-neo` uses the locally initialized ~125K model and synthetic token
sequences. `--model tinystories` loads the ~3.746M pretrained model and uses
the same synthetic task. Both reject a total parameter count of 5M or more.
With a local Flower runtime configured to use its preinstalled dependencies,
select either with a config override such as `--run-config 'model="gpt-neo"'`.

#### Vary frozen-weight precision by client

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

### Run a demo

Run the commands from the repository root with the project installed.

#### Run the TCP demo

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

#### Pretrained TinyStories LLaMA on lightweight clients

The `stories-llama` profile uses the pretrained 15M LLaMA TinyStories
checkpoint. Its context limit is 256 tokens. NumPy trains the `q_proj` and
`v_proj` LoRA factors in FP32. The TCP and Flower trainers dispatch and
receive the same adapter factors they use for other workloads.

Use the [Xenova checkpoint](https://huggingface.co/Xenova/llama2.c-stories15M/tree/17c2f1e)
at revision `17c2f1e`. Download `model.safetensors`, `config.json`,
`tokenizer.json`, `tokenizer.model`, `tokenizer_config.json`, and
`special_tokens_map.json` into a local directory. Use a local
[llama.cpp checkout](https://github.com/ggml-org/llama.cpp) to export the
base GGUF. Install `requirements-server.txt` in the server
environment. Install `requirements-client.txt` in a clean TCP client
environment and use `PYTHONPATH=scripts` from the repository root. Flower
workers also need the Flower runtime. The verified export used llama.cpp
`b5819` and the inference binding used `llama-cpp-python==0.3.19`.

On glibc Linux, use a wheel built for the host or build the binding from
source with `pip install --no-binary llama-cpp-python -r requirements-client.txt`.
The published Linux x86-64 CPU wheel for 0.3.19 links against musl. The Debian
smoke test used the matching llama.cpp `b8531` Ubuntu x64 runtime. With that
runtime, set both `LLAMA_CPP_LIB_PATH` and `LD_LIBRARY_PATH` to the directory
containing its `libllama.so` and CPU backend libraries.

Export the base bundle once and copy the completed directory to each client.
Pass `--llama-cpp` to the TCP server if it needs to create a missing base
bundle at startup. With a prepared bundle the server writes adapter GGUF
files directly from the NumPy factors.

```sh
python -m fedlora.demos.llama.export \
  --source path/to/hf --bundle path/to/bundle --llama-cpp path/to/llama.cpp
```

##### Launch local TinyStories LLaMA clients

Prepare a validation file and two client shards with the
[Dolly shard exporter](#train-tinystories-with-separate-shards), using
`--clients 2 --output shards` for this example. Substitute the paths to
your pretrained source and matching bundle below. Use a new adapter
directory for each run.

```sh
# Terminal 1
PYTHONPATH=scripts python -m fedlora.distributed.server \
  --model stories-llama --method fedit --port 5100 \
  --min-clients 2 --max-clients 2 --ticks 1 --max-length 16 --eval-max-examples 1 \
  --validation-file shards/validation.jsonl --llama-source path/to/hf \
  --llama-bundle path/to/bundle --llama-adapters outputs/llama-run
```

```sh
# Terminal 2
for client in 001 002; do
  PYTHONPATH=scripts python -m fedlora.distributed.client \
    --host 127.0.0.1 --port 5100 --id "local-$client" --rank 8 --steps 1 \
    --train-file "shards/client-$client.jsonl" --llama-bundle path/to/bundle &
done
wait
```

Each client has its own ID and shard and uses the same prepared bundle.
FedIT uses rank 8. The server publishes
`global_lora.npz` and `global_lora.gguf` in each committed version directory,
then replaces `latest.json`. Clients continue to receive their training
snapshot through the job transport. For inference on another device, copy the
complete version directory and publish the matching `latest.json` last.

```sh
PYTHONPATH=scripts python -m fedlora.demos.llama.inference \
  --bundle path/to/bundle --adapters outputs/llama-run "Once upon a time"
```

For Flower, use `model="stories-llama"`, `precision-profile="fp32"`, and
the existing Dolly `dataset-dir`. Set `llama-source`, `llama-bundle`, and
`llama-adapters` in the run configuration. Set `llama-cpp` if the base
bundle needs to be exported. Use an absolute
bundle path visible to each worker and five nodes for the standard Dolly split.
Use a new adapter output directory for each federation run.

#### MASSIVE intent classification with BERT-Tiny

Run these commands from the repository root with the project installed.

```sh
python -m pip install -e './scripts[training]'
python -m fedlora.demos.massive --clients 3 --rounds 6 --method compact
```

For the dashboard, run `python -m fedlora.dashboard --port 8771`, then open
[Massive](http://127.0.0.1:8771/#massive). Choose 3–5 devices, the
number of training jobs per device, an aggregation method, and optional upload
dropout. The dashboard shows each device's domains and local steps, aggregation,
evaluation by adapter version, and side-by-side intent predictions. MASSIVE
launches local TCP workers and uses PyTorch and PEFT for BERT-Tiny training.
The validation chart switches between accuracy and cross-entropy and can
show overall scores, seen or unseen intents, or individual devices. Its
client-progress chart follows distributed optimizer steps and uploads while
the run is active. The test results and local-only controls appear in the
knowledge transfer table after training.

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

##### Offline rehearsal

Install the [pinned CPU environment](AGENTS.md#reproduce-the-cpu-demo-environment)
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

## Packaged clients and Android

### Run a packaged client

For desktop platforms and glibc Linux, build an archive using the
[lightweight Linux ARM64 recipe](#build-the-lightweight-llama-client) or the
[full CPU packaging workflow](#standalone-tcp-client). Extract the build for
your platform. The executable includes its Python runtime. For Android, use
the [native Termux source client](#run-the-arm64-client-on-android-with-termux).

```sh
./fedlora-client --host 192.168.1.20 --port 5100 --id laptop-a --rank 4 --steps 2
```

Run `./fedlora-client --web-ui` to configure, start, and stop the client from
a browser on the training device. [Client UI instructions](#control-a-client-in-the-browser)

On Windows, use `.\fedlora-client.exe` with the same flags. For the
[TinyStories GPT-Neo server](#train-tinystories-with-separate-shards), add
`--train-file client-001.jsonl`. The client reads the pinned model from the Hugging
Face cache or downloads it on first use. The
[LLaMA profile](#pretrained-tinystories-llama-on-lightweight-clients) also needs the
matching local model bundle.

### Standalone TCP client

The **Package TCP client** workflow runs on demand and on `v*` tags. It builds
one executable per target and uploads its archive after the executable completes
a TinyStories job against the project TCP server. Choose the archive for your
device from the workflow run's artifacts.

| Artifact target | Target device |
| --- | --- |
| `linux-x86_64` | 64-bit Intel or AMD Linux. Built on Ubuntu 22.04. |
| `linux-arm64` | 64-bit ARM Linux. Built on Ubuntu 22.04. |
| `windows-x86_64` | 64-bit Intel or AMD Windows. |
| `macos-arm64` | Apple silicon on macOS 14 or later. |

Extract the tar archive and move `fedlora-client` or `fedlora-client.exe` to the
device. The executable bundles Python, NumPy, PyTorch, and PEFT. It unpacks
these libraries into the system temporary directory when it starts, so allow
space there. The command also works from a directory with spaces in its path.

The binary connects to `fedlora.distributed.server` and supports the fixture,
GPT-Neo, and TinyStories CPU backends. Use a unique `--id` per device and pass
`--train-file` for TinyStories. TinyStories reads its pinned checkpoint from the
Hugging Face cache or downloads it on first use. To work offline, copy the cache
onto the device and set `HF_HOME` and `HF_HUB_OFFLINE=1`. The NF4 extra and the
demo-specific classification launchers use the Python installation path.

#### Build and test locally

Use a fresh Python 3.13 environment on the target platform. Install the CPU
PyTorch wheel first. For Linux and Windows, use:

```sh
python -m pip install 'torch==2.15.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
```

On Apple silicon, use `python -m pip install 'torch==2.15.0'`. From the repository
root, continue with:

```sh
python -m pip install -r scripts/client_binary/requirements.txt
python -m pip check
python -m PyInstaller --noconfirm --distpath outputs/client-binary --workpath outputs/client-binary/build scripts/client_binary/client.spec
python scripts/client_binary/smoke.py outputs/client-binary/fedlora-client
```

Append `.exe` to the last path on Windows. The smoke test starts the server
from source, copies just the executable to a separate directory, trains a
local shard, and checks that the server commits its upload.
Use `--model gpt-neo` or `--model fixture` for a smoke test without model
downloads.

##### Cross-build Linux ARM64

On an x86-64 Linux host with Python 3.13, use PEX and
[Science 0.21](https://github.com/a-scie/lift/releases/tag/v0.21.0) to bundle
the ARM64 interpreter and the ARM64 training wheels. Place the Science
executable on your PATH or pass its path in `SCIENCE`.

```sh
python -m pip install pex==2.106.0
bash scripts/client_binary/build_arm64.sh
```

The build writes `outputs/client-arm64/fedlora-client-linux-arm64.tar`.
On its first launch this build extracts the runtime into a user cache.

##### Control a client in the browser

Run the following on the device that will train.

```sh
./fedlora-client --web-ui
```

Open [the local client UI](http://127.0.0.1:8766) on that device. Enter the
training server address, device ID, and local training paths, then select
**Start client**. The page shows optimizer steps and acknowledged uploads.
**Stop client** leaves the server run at the next safe point, which can be
after the current optimizer step. Use `--ui-port` to change the local port.
The usual client flags prefill the form, so you can set `--host`,
`--train-file`, and `--llama-bundle` on the command line.

From a source checkout, run `PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui` from the repository root.

##### Build the lightweight LLaMA client

Use the same PEX and Science tools with the `stories-llama` build profile.

```sh
bash scripts/client_binary/build_arm64.sh outputs/client-arm64/stories-llama stories-llama
```

The build writes `fedlora-stories-llama-client-linux-arm64.tar` in the
specified directory. It bundles Python, NumPy, and Tokenizers for TCP training.
The binary defaults to the portable ARMv8 OpenBLAS kernel. An explicit
`OPENBLAS_CORETYPE` overrides that setting.
Copy one local Dolly JSONL shard and the exported LLaMA training bundle to
the device. The training client reads `base.json`, `base_weights.npz`,
`config.json`, and `tokenizer.json` from the bundle.

```sh
tar -xf fedlora-stories-llama-client-linux-arm64.tar
./fedlora-client --host 192.168.1.20 --port 5100 --id arm64-01 \
  --train-file client-001.jsonl --llama-bundle ./bundle --rank 8 --steps 2
```

The server must run the [pretrained LLaMA profile](#pretrained-tinystories-llama-on-lightweight-clients).

To smoke-test the archive on ARM64, run from the repository root. Pass
`--runner` with the path to an emulator launcher when testing on x86-64.

```sh
python scripts/client_binary/smoke.py outputs/client-arm64/stories-llama/fedlora-client \
  --model stories-llama --llama-source path/to/hf --llama-bundle path/to/bundle
```

### Run the ARM64 client on Android with Termux

The Android target runs the NumPy `stories-llama` TCP client from source in
Termux with Android's Bionic runtime. The phone uses native Python, NumPy,
and Tokenizers for local training. This path drops Debian, PRoot, glibc, and
PyTorch from the phone setup. The training server stays on your computer.
The fixture and source commands below are ready for a device test. Completing
the LLaMA run requires a working native Tokenizers build.

#### 1. Prepare native Termux and the source checkout

Install Termux from [F-Droid](https://f-droid.org/packages/com.termux/) or the
[official Termux releases](https://github.com/termux/termux-app/releases).
Install Python and [Termux's NumPy package](https://github.com/termux/termux-packages/blob/master/packages/python-numpy/build.sh).

```sh
pkg update
pkg install python python-numpy
dpkg --print-architecture
python --version
python -c 'import numpy; print(numpy.__version__)'
```

On ARM64 the architecture should be `aarch64`. The project's declared Python
range is 3.11–3.13. Record the installed version. If Termux supplies a newer
version, verify the client explicitly on that version before marking it
supported. Copy the checkout's `scripts/` directory into `$HOME/federated-lora/`
in Termux private storage. The source commands below run from that directory.

#### 2. Check the connection with the NumPy fixture

Connect both devices to the same Wi-Fi. On the computer, activate the project
Python environment and run from the repository root.

```sh
mkdir -p outputs
python -m fedlora.distributed.server --listen 0.0.0.0 --port 5100 \
  --model fixture --min-clients 1 --max-clients 1 --ticks 1 \
  --join-timeout 180 --reply-timeout 180 --events outputs/android-fixture.jsonl
```

In Termux, substitute the computer's Wi-Fi IP for `192.168.1.20`.

```sh
cd "$HOME/federated-lora"
PYTHONPATH=scripts python -m fedlora.distributed.client \
  --host 192.168.1.20 --port 5100 --id android-01 --rank 2 --steps 1
```

Check for an acknowledged upload on the phone and a version-1 commit on the
server. For a timeout, check whether the computer's firewall allows TCP port
5100 on your local network and whether the Wi-Fi allows device-to-device traffic.

#### 3. Verify Tokenizers and run one LLaMA training step

Copy a local Dolly JSONL shard to `client-001.jsonl` and the matching
[exported model bundle](#pretrained-tinystories-llama-on-lightweight-clients)
to `bundle/` in the phone's source directory. The client reads `base.json`,
`base_weights.npz`, `config.json`, and `tokenizer.json`.

[Tokenizers 0.22.2](https://pypi.org/project/tokenizers/0.22.2/#files) has no
Android wheel on PyPI. Obtain or build the Rust extension for
AArch64 Android/Bionic and the phone's CPython. Record its provenance and run
this check before attempting training.

```sh
python -c 'from tokenizers import Tokenizer; print(Tokenizer.from_file("bundle/tokenizer.json").encode("Once upon a time", add_special_tokens=False).ids)'
```

On the computer, start the preconfigured LLaMA training server with the same
model and a separate Dolly validation shard. For the first test, use one
client, one round, and context length 16.

```sh
python -m fedlora.distributed.server --listen 0.0.0.0 --port 5100 \
  --model stories-llama --method fedit --min-clients 1 --max-clients 1 \
  --ticks 1 --max-length 16 --eval-max-examples 1 \
  --join-timeout 180 --reply-timeout 180 --validation-file shards/validation.jsonl \
  --llama-source path/to/hf --llama-bundle path/to/bundle \
  --llama-adapters outputs/android-llama --events outputs/android-llama.jsonl
```

In Termux, start the client web UI with the server address and local paths.

```sh
PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui \
  --host 192.168.1.20 --port 5100 --id android-01 --rank 8 --steps 1 \
  --train-file client-001.jsonl --llama-bundle bundle
```

Open [the client UI](http://127.0.0.1:8766) on the phone and select **Start
client**. The smoke test passes when the UI shows an acknowledged upload and
the server publishes version 1 in both NPZ and GGUF. Omit `--web-ui` to run
the same job directly in Termux. Record results under [DEVICE-01](TASKS.md#device-01--native-termux-on-arm64).

## Reproduce the experiments

The maintained tools cover the Dolly comparison, the matched full-holdout
baseline, the dropout pilot and sweep, and the system profiler. The targeted
policy, clipping, influence report, and mixed-precision study scripts are
available at Git revision `3316e27`. Their results are in the
[research record](#design-and-research-record).

### Run the Dolly-15k comparison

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

#### Run the round-based aggregation baselines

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

### Reproduce the matched full-holdout study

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

### Compare all aggregation methods

The benchmark runs every registered aggregation method across a shared condition
matrix, ranks the methods by final quality and upload efficiency within each
condition, and writes a Markdown report with convergence, quality, and cost
charts. The default fast fixture matrix uses three seeds and eight ticks. The
fixed-rank methods (`fedit` and `ffa-lora`) are omitted only from the mixed-rank
condition, where they cannot run.

```sh
python -m pip install -e './scripts[report]'
python -m fedlora.aggregation_study --output outputs/aggregation-benchmark
```

The default conditions cover clean training, 30% random, correlated, and
bursty upload loss, delayed replies, skewed client weights, and mixed client
ranks. Choose methods or conditions with `--methods` and `--conditions`, and
change the model or training budget with `--model`, `--dataset-dir`, `--seeds`,
and `--ticks`. Re-running with the same settings resumes completed cells;
`--force` reruns them and `--no-charts` skips matplotlib. The report includes
the primary lower-is-better metric, which is detected from the backend, and raw
simulation rows remain in `runs/`. A language-model smoke run with synthetic
GPT-Neo selected `synthetic_loss`; fixture results are for method comparison,
not language-model quality claims. [Fixture report](outputs/aggregation-benchmark/results.md) ·
[Charts](outputs/aggregation-benchmark/quality-heatmap.png)

### Run the paired dropout pilot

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

### Run the dropout rate sweep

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

### Measure client influence and system cost

```sh
python -m fedlora.dropout_study --output outputs/influence-pilot \
  --conditions correlated no-cap --measure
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

## Design and research record

**Project record as of 7 December 2026**

**Theme 1 · Efficient AI at Scale · Problem 1 · Cheap Fine-Tuning Across Weak, Scattered Devices**

### Problem and project scope

Organizations can have useful data distributed across machines that cannot share their raw records or independently fine-tune a large model. The project makes these devices contributors to one shared model using CPU-capable, parameter-efficient fine-tuning. Clients train adapters of different sizes, have different amounts of data and compute, and can return updates late or miss uploads. The project tests these conditions together.

LoRA trains small matrices `A` and `B` on top of frozen model weights. Their effective change is `ΔW = B @ A`, so independently averaging `A` and `B` generally produces a different update from averaging `B @ A`. Different ranks also give the client matrices different shapes. The toolkit implements published aggregation approaches, a buffered server with controls for client influence, and a reproducible harness for testing their quality and cost. The main experiments use models under five million parameters.

The project meets the core demonstration requirements through five heterogeneous simulated clients, per-version evaluation of the shared adapter, and a measured reduction in held-out loss. The stretch work includes controlled mid-run upload loss, live delayed replies and timeouts, and comparisons with five federated methods and a pooled centralized reference.

### Completed engineering work

#### Repository layout and task interfaces

| Area | What was built |
| --- | --- |
| [`flower/`](flower) | Upstream Flower 1.43.0 is pinned at `4f9be0f` in a separate Git submodule. The experiment and application implementations live in the project package. |
| [`scripts/fedlora/distributed/`](scripts/fedlora/distributed) | Reusable TCP server and client, wire protocol, Flower ServerApp and ClientApp, shared job setup, and local shard export and loading. |
| [`scripts/fedlora/aggregation/`](scripts/fedlora/aggregation) | One implementation file per method, common request types, a method registry, and shared buffered delta weighting. |
| [`scripts/fedlora/`](scripts/fedlora) | Device profiles, simulation and live scheduler, Dolly preprocessing, PEFT training, adapter operations, checkpoints, telemetry, profilers, study runners, and report generation. |
| [`scripts/fedlora/demos/`](scripts/fedlora/demos) | Seeded launchers and task-specific models, datasets, evaluation, and UI. MASSIVE uses the shared TCP server and client. |
| [`dashboard.py`](scripts/fedlora/dashboard.py), [`dashboard_ui/`](scripts/fedlora/dashboard_ui), [`inference/`](scripts/fedlora/inference) | Browser training console and reusable model inference interface. Inference also runs independently as a separate process. |
| [`tests/`](tests), [`.github/workflows/`](.github/workflows), [`scripts/client_binary/`](scripts/client_binary) | Regression and integration tests, CI definitions, standalone executable builds, packaging smoke tests, and Android setup. |

Custom tasks plug in through a `Backend` with adapter initialization, local training, and evaluation. The server uses the initializer and evaluator, and each client supplies the task's local training implementation. Task-specific code and assets remain in their demo folders. The transport and aggregation operate on named matrix factors, which allowed the same core to serve language modeling and intent classification.

#### Heterogeneous clients and training runs

- Added a sequential simulator for deterministic tests and experiments, a Flower application runnable with `flwr run`, and independent TCP clients runnable on loopback or a local network.
- Added reproducible profiles for dataset size, rank, local optimizer steps, simulated reply delay, and frozen-weight precision. Ranks are 2, 4, 8, and 16. The default five-device template pairs ranks `[16, 8, 8, 4, 2]` with local steps `[8, 4, 4, 2, 1]` and delay ticks `[0, 0, 1, 1, 2]`. Fixed-rank methods use a common rank.
- Implemented clean, random, bursty, and capability-correlated outage schedules. A burst skips consecutive uploads for one client. Correlated loss gives slower profiles higher probability of missing an upload. Trace experiments can apply an exact number of losses after the local work has been performed, holding the planned optimizer workload constant.
- Made the Flower roster configurable at startup and shared versioned scheduling across live Flower and TCP. The Dolly partitioning recipe and main benchmark use five clients. The TCP roster uses configurable minimum and maximum counts and a registration window. A seeded launcher starts a random set of independent workers, or a specified number of workers, with varied profiles.
- Implemented Flower **trace mode** for seeded delays and upload loss independent of process timing. **Live mode** uses actual reply arrivals and timeouts. Fast clients can start another job while slower clients still train against an older adapter.
- Added FP32, FP16, and bitsandbytes NF4 support for frozen weights. The matched mixed profile uses FP16 on three clients and NF4 linear layers on two clients. NF4 keeps embeddings, the tied output head, biases, and normalization parameters in FP16. Adapter factors, communication tensors, and server evaluation remain FP32. [Profiles and outage implementation](scripts/fedlora/profiles.py), [Flower configuration and precision instructions](#vary-frozen-weight-precision-by-client)

#### Aggregation methods

| Method key | Algorithm and role |
| --- | --- |
| `fedit` | FedIT-style weighted A/B factor averaging at common rank 8. This is the naive synchronous reference. |
| `fedit-padded` | Experimental rank-spread control. Aligns factor slots by prefix and zero-pads the remaining slots before averaging. |
| `ffa-lora` | Every client freezes the same seeded A and trains B. The transport sends only B and validates the shared A fingerprint. |
| `flora` | Stacks weighted factors to represent a sum of effective updates. Each client starts a fresh adapter at its own rank against the accumulated update. The implementation folds large stacks into a bounded checkpoint. |
| `flexlora` | Reconstructs and averages the clients' effective adapter matrices, uses dense SVD, and distributes leading directions for each client rank. |
| `dense` | Applies buffered weighted client deltas and forms the full effective update before SVD. This is the server-cost comparison for compact SVD. |
| `compact` | Applies the same buffered weighting using stacked factors, QR reductions, and SVD on the reduced core. The merge operates directly on the factors of `ΔW`. The reduced core can reach the layer dimensions when enough factors are stacked. |
| `central` | Pooled centralized LoRA reference in the experimental runner, with rank 8 and a matched planned optimizer-step budget. |

Round-based methods combine replies at the end of the round. Buffered methods save the adapter version and factors dispatched to each client. For a reply, the delta is the trained effective adapter minus the one dispatched. A commit adds weighted deltas to the current global adapter and refactors it to the configured server rank. Clients receive the leading factors appropriate to their rank. The compact and dense variants recover the same truncated effective update up to numerical tolerance for the matched inputs. [Method registry](scripts/fedlora/aggregation/__init__.py), [Factor algebra](scripts/fedlora/adapters.py), [Published baseline references](#run-the-round-based-aggregation-baselines)

#### Buffered aggregation and influence controls

1. Dispatch one versioned job per available device and keep a record of the initialization.
2. Accept complete, valid replies and record the age as `current version - dispatch version`. Expire replies that exceed the deadline or maximum staleness.
3. Commit when the buffer fills or the wait limit is reached. Drain remaining accepted replies before finishing.
4. Normalize base weights by capped example counts. Multiply each by a staleness discount and clipping factor. Reconstruct the published rank-limited adapter from the weighted deltas.
5. Write dispatch and receipt versions, accepted ages, job outcomes, weights, and evaluation data to telemetry. Optionally rerun each merge with one client omitted to quantify influence.

With capping enabled, the base weight is `min(n_i, cap) / sum_j min(n_j, cap)`. The staleness multiplier is `(1 + age)^(-power)`. The clipping multiplier is `min(1, norm_bound / ||delta||_F)` across the adapted layers when clipping is enabled. Each control can be turned off independently. The Gini coefficient uses cumulative leave-one-out distances across the roster, including clients with zero accepted updates. The counterfactual repeats weighting and rank truncation before measuring the Frobenius distance between the two effective published adapters. [Shared scheduler](scripts/fedlora/live.py), [Merge policy](scripts/fedlora/aggregation/buffered.py), [Influence measurement](scripts/fedlora/influence.py)

#### TCP transport and local data handling

- Added separate `fedlora.distributed.server` and `fedlora.distributed.client` CLI entry points, used by the local demonstration launchers and capable of running on separate hosts.
- Added registration, variable-size rosters, one outstanding job per client, periodic polling, progress updates, acknowledgements, deadlines, graceful departure, and retry of interrupted requests. A saved session ID lets a client reconnect as the same device during a run.
- Added explicit job tickets and checks for duplicate, expired, malformed, mismatched, and non-finite adapter updates. TCP uses length-prefixed JSON metadata and raw FP32 matrices with size and shape validation.
- Added Dolly shard export for independent clients and a separate server validation file. Each worker reads its own shard. The wire payload contains factors, job and device metadata, and progress, along with the shared model configuration. The LAN transport is plain TCP with an optional shared token.
- Stored final model adapters as `.npz` checkpoints with model settings and written metrics. Intermediate adapter versions are observable through telemetry and evaluation. A run can publish multiple global versions while retaining a single final adapter for deployment. [TCP instructions](#run-independent-clients-over-tcp), [TCP protocol](scripts/fedlora/distributed/protocol.py)

#### Browser console and inference

- Built a local dashboard with run start and stop, method and device settings, data-split selection, and trace/live transport controls. It shows real optimizer progress, uploads, drops, timings, server aggregation, commit ages, validation, and available influence measurements. Run settings and logs are exportable.
- Built a separate local inference service and a dashboard Chat tab that share model loading and generation code. Both load full pretrained TinyStories and discover saved global adapters. A checkpoint can be passed explicitly to the standalone service.
- Added streamed CPU text generation, prompt history, temperature, token limit, cancellation, and safe switching between models. Log records capture model discovery, checkpoint loading, timings, token counts, and errors.
- Added story continuation and Dolly instruction prompt formats and an adapter strength control to compare behavior from the same base model. Dashboard chat uses the full TinyStories checkpoint. Saved adapter chat defaults to story continuation at 25% adapter strength, while the training evaluations load the full adapter. Qualitative chat is supplementary to held-out evaluation.
- Integrated classification views with per-device domain lists and local budgets, training and merge progress, baseline and adapter predictions, evaluation per version, and seen/unseen intent comparisons against local-only controls. [Training console and Chat](#open-the-training-console), [Inference implementation](scripts/fedlora/inference)

### Technology stack

| Technology | Project use |
| --- | --- |
| Python 3.11–3.13, setuptools, pip and virtual environments | Application package, experiments, reproducible dependency installation, and standalone CLI entry points. The pinned Linux CPU environment is for Python 3.13. |
| Flower 1.43.0, Ray simulation, Flower Message API | Flower-native orchestration with custom ServerApp and ClientApp, local simulated supernodes, actual Flower replies, and telemetry. The pinned CPU environment uses Ray 2.55.1. |
| PyTorch, Hugging Face Transformers, PEFT, Tokenizers and Hugging Face Hub | Load pinned backbones and tokenizers, train LoRA attention adapters, evaluate on held-out text, and run local inference. The binary build pins CPU PyTorch 2.15.0, Transformers 4.57.6, PEFT 0.22.0, and Tokenizers 0.22.2. |
| NumPy and BLAS | Adapter representation, exact stack operations, QR/SVD, norm and influence calculations, fixtures and synthetic classifier. The CPU and binary environments pin NumPy 2.5.5. |
| bitsandbytes 0.50.0 | Optional NF4 frozen linear weights during PEFT training. |
| Python sockets, `socketserver`, threading, JSONL and NPZ | LAN communication, versioned job dispatch and telemetry, reproducible result records, and checkpoint persistence. |
| HTML, CSS, vanilla JavaScript and Python HTTP services | Training console, classifier UI, and streaming inference interface. |
| Matplotlib | Convergence, baseline, dropout, clipping, and system-cost charts. |
| `unittest`, Git and GitHub Actions | Regression and smoke testing, source versioning, pinned builds, and CI workflow definitions. |
| PyInstaller, PEX, Science/scie, and python-build-standalone | Native binary pipeline and an x86-64-to-ARM64 cross-build with bundled Python and dependencies. |
| Debian 13, QEMU user-mode ARM64, Termux and PRoot-Distro | ARM64 execution checks on the build host and documented deployment on an Android device. |

See the [package configuration](scripts/pyproject.toml), [CPU dependency pins](scripts/requirements-cpu-linux-py313.txt), and [binary dependency pins](scripts/client_binary/runtime-requirements.txt).

### Models and datasets

| Model or workload | Size and role | Data |
| --- | --- | --- |
| TinyStories 2K | Compact research backbone made from the first and last pretrained TinyStories blocks, the first 2,048 BPE tokens, and the original end-of-text token. Used for the matched baseline, policy, precision, and clipping studies. | Dolly-15k with identical tokenizer and holdouts across methods in each comparison. |
| `roneneldan/TinyStories-1M` | About 3.746M parameters in the full pinned model. Used for the dashboard, text generation, early Dolly pilots, and the TinyStories TCP workflow. | Dolly-15k for instruction fine-tuning, plus synthetic sequences in early integration checks. |
| `google/bert_uncased_L-2_H-128_A-2` | BERT-Tiny, about 4.38M parameters including the fitted intent head. LoRA targets attention query and value projections. | Amazon MASSIVE 1.1 US English, 60 intents and 18 domains, using official train, validation, and test partitions. |
| Local GPT-Neo configuration | About 125K parameters, initialized locally. A fast PEFT training and Flower integration check. | Seeded synthetic token sequences. |
| Linear NumPy LoRA fixture | Small download-free numerical task for simulation, transport, and packaging checks. | Purpose-built synthetic samples. |

Dolly preparation deduplicates instruction/context pairs, holds out global validation examples by category, and assigns the rest with Dirichlet preferences and 50/25/15/7/3% quantity targets. The language-model trainer masks prompts and padding when computing response-token loss and uses AdamW on PEFT adapter parameters, with LoRA scaling of 1 on the query and value projections. Seeds 17, 23, and 41 are used for the main study. Each split has 1,483 global holdout examples. For seed 17, the five training shards contain 6,002, 3,001, 1,801, 841, and 360 examples, with client holdouts of 667, 333, 200, 93, and 40. The dataset revision, input hash, and split manifest are recorded. [Dolly preparation](scripts/fedlora/dolly.py), [Model trainer](scripts/fedlora/language_model.py), [MASSIVE documentation](#massive-intent-classification-with-bert-tiny)

### Experiment design and verified results

#### Matched Dolly-15k comparison

The completed FP32 study uses TinyStories 2K, five heterogeneous devices, seeds 17/23/41, context length 48, and eight planned training ticks with 19 optimizer steps per tick across the cohort. Federated methods use the same per-seed local step and supervised-token schedules and compare 0% and 30% capability-correlated upload loss. During training, 24 held-out examples per split are evaluated at checkpoints. Initialization and final evaluation use the complete global and per-client holdouts. The checkpoint target is a 0.10-nat reduction in global response-token loss from the initialized model. One tick schedules local work, while one adapter version records a committed server merge.

| Method | Upload loss | Global perplexity | Worst-client perplexity | Upload KiB per tick | Ticks to target |
| --- | --- | ---: | ---: | ---: | ---: |
| Centralized LoRA | Pooled | 1,652.9 ± 60.2 | 1,828.9 ± 129.1 | 0.0 | 1 |
| FedIT-style | 0% | 2,727.3 ± 76.4 | 2,967.6 ± 217.9 | 80.0 | 1 |
| FedIT-style | 30% correlated | 2,839.4 ± 125.4 | 3,086.5 ± 237.9 | 56.0 | 1 |
| FFA-LoRA | 0% | 7,292.7 ± 460.3 | 7,732.3 ± 813.0 | 40.0 | 1 |
| FFA-LoRA | 30% correlated | 7,532.1 ± 527.9 | 7,986.1 ± 772.1 | 28.0 | 1 |
| FLoRA | 0% | 4,024.4 ± 145.6 | 4,337.7 ± 296.6 | 76.0 | 1 |
| FLoRA | 30% correlated | 4,245.0 ± 54.8 | 4,554.0 ± 210.1 | 58.3 | 1 |
| FlexLoRA | 0% | 2,760.1 ± 149.5 | 3,027.1 ± 333.7 | 76.0 | 1 |
| FlexLoRA | 30% correlated | 2,922.1 ± 187.3 | 3,165.2 ± 298.6 | 58.3 | 1 |
| Buffered compact SVD | 0% | 5,128.2 ± 93.4 | 5,454.2 ± 314.6 | 76.0 | 2 |
| Buffered compact SVD | 30% correlated | 5,116.7 ± 111.1 | 5,433.0 ± 219.1 | 58.3 | 2 |

Perplexity is mean ± sample standard deviation across three seeds. Lower is better. All methods reached the benchmark target in all three seeds. Tensor byte counts exclude transport framing.

- **Best final quality among federated methods.** Fixed-rank FedIT-style had the lowest global and worst-client perplexity in both matched conditions. FlexLoRA was the closest heterogeneous-rank method. FFA-LoRA had the smallest upload sizes in this comparison.
- **Convergence despite heterogeneous, unreliable devices.** With 30% correlated loss, compact SVD reduced mean complete-holdout response loss from about 13.82 to 8.54 nats per token. It committed eight adapter versions and accepted 27 of the 40 attempts in each seed. Twelve uploads per seed were deliberately skipped, leaving 28 potential deliveries under the loss schedule before server filtering.
- **Cost of widening ranks.** With no dropout, flat ranks `[8, 8, 8, 8, 8]` and wide ranks `[2, 16, 16, 2, 4]` both sum to 40 and use 152 rank-steps per tick. The wide layout raised global perplexity by 53.9% ± 6.9% with padded factor averaging and 2.7% ± 2.8% with compact SVD. Worst-client increases were 53.2% ± 7.1% and 2.6% ± 2.9%, respectively.

These results measure likelihood of held-out responses on a small, restricted-vocabulary model. Perplexity is the exponential of mean token negative log-likelihood. It is useful for comparing the same tokenizer and test data. KL divergence from the pretrained output distribution would measure drift from that baseline. The recorded language-model comparisons report cross-entropy and perplexity, and the classification evaluations report accuracy and cross-entropy. [Matched results](outputs/matched-fp32/results.md), [Run metrics](outputs/matched-fp32/summary.json), [Comparison and convergence chart](outputs/matched-fp32/comparison.png), [Rank-spread chart](outputs/matched-fp32/rank-spread.png)

#### Dropout, influence and clipping

- Ran a full-vocabulary TinyStories dropout pilot with paired zero, random, and capability-correlated 30% loss schedules, plus separate capping, clipping, and staleness ablations. Extended the sweep to 10%, 30%, and 50% under random, bursty, and correlated schedules, using three seeds and eight global validation examples per split in the short pilot. Those runs lost exactly 2, 6, or 10 of 20 planned uploads at each rate. Participation, upload bytes, per-client metrics, and paired changes were logged.
- The short sweep saw lower mean worst-client perplexity for correlated than random loss at all three rates. At 50%, the paired difference was −12.3% ± 7.9%. This is specific to the tested schedules and short holdouts. In the full-holdout compact-SVD comparison, 30% loss changed paired global perplexity by −0.18% ± 3.91% relative to zero loss.
- Ran the full-holdout ablation under the same 30% correlated loss and delayed replies. The reference enabled a 3,000-example cap, clipping at 0.5, and staleness exponent 1. Disabling one control at a time showed the following trade-offs.

| Compact SVD policy | Global perplexity | Worst-client perplexity | Influence Gini |
| --- | ---: | ---: | ---: |
| All controls on | 5,116.7 ± 111.1 | 5,433.0 ± 219.1 | 0.387 ± 0.036 |
| Cap off | 4,914.1 ± 94.6 | 5,226.4 ± 195.7 | 0.431 ± 0.064 |
| Clipping off | 3,589.1 ± 220.2 | 3,857.5 ± 256.8 | 0.428 ± 0.039 |
| Staleness discount off | 4,776.6 ± 45.6 | 5,088.5 ± 214.2 | 0.351 ± 0.010 |

The cap and clipping reduced concentration of leave-one-out influence in this comparison at a cost in final perplexity. Disabling the staleness discount improved both global perplexity and influence Gini for this trace. The scheduler still enforces reply expiration.

- Ran an initial clipping threshold search, a refined search, and an independent confirmation. Bounds 1.0 and 0.875 were selected in separate 30% tuning phases. Their mean influence penalties exceeded the 0.020 allowance on their respective 50% stress traces.
- Locked a 0.75 bound and compared it against 0.5 on two fresh 50% correlated schedules per Dolly split. The 0.75 bound improved global perplexity by 15.5% ± 1.0% and worst-client perplexity by 14.8% ± 1.5%. Mean Gini rose by 0.0124 ± 0.0098, within the 0.020 allowance on average. Four of the six schedules individually met the allowance. The bound is an experimental result with a recorded configuration.

[Dropout sweep](outputs/dropout-sweep/summary.json), [Dropout plot](outputs/dropout-sweep/sweep.png), [Influence pilot](outputs/influence-pilot/summary.json), [Policy ablations](outputs/policy-ablation/results.md), [Clipping selection](outputs/clipping-study/results.md), [Refinement](outputs/clipping-refinement/results.md), [Confirmation](outputs/clipping-confirmation/results.md)

#### Mixed precision and system costs

- Ran matched FP32, FP16, and mixed FP16/NF4 compact-SVD runs at 0% and 30% correlated loss across all three seeds, and ran the four synchronous methods under mixed precision at 30% loss. The largest absolute mean paired global change across the five methods at 30% loss was 0.59%, for FlexLoRA. Compact SVD reported 5,116.7 ± 111.1 global perplexity for FP32, 5,130.0 ± 111.5 for FP16, and 5,115.7 ± 96.4 for mixed precision.
- The isolated CPU client measurements found frozen parameter storage of about 1.381 MiB for FP32, 0.690 MiB for FP16, and 0.550 MiB for the tested NF4 clients. Peak process RSS stayed roughly 810–837 MiB across the cases. On the tested CPU, low-precision local training was slower. For the rank-2 one-step client, medians were 0.080 s in FP32, 0.348 s in FP16, and 0.381 s in NF4.
- Profiled dense and compact SVD under identical inputs in fresh, single-threaded CPU workers, with 30 timed runs after warm-up. For two low-rank clients, the SVD input per adapted layer fell from 32 KiB in dense SVD to 6.125 KiB in compact SVD, and median merge time fell from 6.61 ms to 5.49 ms. With all five clients, both SVD inputs were 32 KiB and compact SVD took 19.44 ms versus 13.78 ms for dense SVD. Peak RSS for both aggregation workers was around 44 MiB. The reduced solver's advantage depends on the stacked rank relative to the layer shape.

[Matched precision results](outputs/matched-precision/results.md), [Client cost plot](outputs/matched-precision/client-cost.png), [Dense versus compact system profile](outputs/matched-fp32/system-profile.json)

#### Live transport checks

- A real Flower fixture run accepted all five uploads and committed version 3. It recorded replies from devices dispatched against version 0 arriving at server versions 1 and 2.
- A live Flower timeout run accepted four updates, timed out one, and committed version 2. The GPT-Neo run accepted ten updates from five clients, committed version 6, and demonstrated dispatching new work while older jobs were still in flight.
- The three-client TCP stability rehearsal processed all six fixture attempts and finished at version 2 with a fixture MSE of 0.1045. The standalone binary smoke tests checked update upload and server commit from a copied executable in a separate working directory. [Live Flower results](outputs/live-flower/summary.json), [TCP stability events](outputs/stability/tcp/events.jsonl), [Packaged client smoke test](scripts/client_binary/smoke.py)

### Classification and knowledge transfer

#### BERT-Tiny on Amazon MASSIVE

The demo starts by evaluating a pretrained BERT-Tiny encoder with a calibrated classifier head. After distributed PEFT LoRA training, it evaluates the shared adapter against the initial classifier and budget-matched local-only adapters. A stratified 20% reservation from the official training partition fits the shared 60-way head. The encoder and head provide the starting classifier and the head stays frozen during LoRA training. The remaining training samples are separated by domain. Each client combines local-intent loss with global-label loss, weighted 0.8 and 0.2. The server scores the official validation split after commits and evaluates the final models on the official test split.

| Example device assignment | Domains at seed 17 | Training examples | Rank | Steps per job |
| --- | --- | ---: | ---: | ---: |
| Device 1 | Calendar, cooking, datetime, general, lists, music | 3,060 | 8 | 32 |
| Device 2 | Alarm, audio, IoT, play, recommendation, weather | 3,064 | 4 | 26 |
| Device 3 | Email, news, QA, social, takeaway, transport | 3,087 | 2 | 20 |

| Seed | Initialized test accuracy | Federated test accuracy | Initialized test loss | Federated test loss |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 65.87% | 69.57% | 1.3028 | 1.1902 |
| 23 | 63.08% | 67.89% | 1.3854 | 1.2343 |
| 41 | 64.09% | 67.25% | 1.3248 | 1.2347 |
| Three-seed mean | 64.35% | 68.24% | 1.3377 | 1.2197 |

Each of these compact-SVD runs used three devices, six device-job rounds, zero simulated upload loss, and 2,974 official test examples. Each produced a saved adapter at version 6. Across the nine device-seed pairs, mean accuracy on intents outside a device's training shard was 68.22% with the shared adapter and 46.74% with a local-only adapter. The shared adapter won all nine comparisons. This is evidence that devices benefit from domains held by their peers. [Demo documentation](#massive-intent-classification-with-bert-tiny), [Seed 17](outputs/stability/offline-dashboard/massive/20261206-173703-f60282/results.json), [Seed 23](outputs/stability/massive-23/results.json), [Seed 41](outputs/stability/massive-41/results.json)

#### Supplemental demonstrations

- The tiny GPT-Neo and NumPy fixture workflows exercise transport, model setup, LoRA math, and failure handling quickly. The full TinyStories story generator provides a qualitative pre/post comparison. The matched Dolly benchmark and the public MASSIVE test are the primary evaluation material. [Local demo commands](#run-a-demo)

### Stability, reproducibility and deployment

- Pinned CPU dependencies and added a GitHub Actions stability workflow. The workflow checks the install, runs the offline regression suite, and asserts that all three TCP fixture clients upload and that the server commits an update.
- Added tests for factor math and rank handling, checkpoint loading, PEFT training and Flower integration, seeded partition and replay, influence calculations, networking and transport validation, timeout and dropout handling, mixed-precision paths, dashboard cancellation, and the MASSIVE demo. On 7 December 2026, the full offline run with bitsandbytes passed all 51 tests, including NF4 client training and upload. The pinned base CPU environment passed the 50 tests applicable to its installed dependencies.
- Added checksummed data splits and pinned model revisions. Study runners validate matching settings, split hashes, upload schedules, optimizer/token budgets, and evaluation counts. Reports use saved run records. Completed runs are written atomically and can be reused. The archived precision and clipping studies also cached individual training batches.
- Rehearsed the pinned CPU environment, ran the three-seed MASSIVE benchmark from cached assets, exercised offline dashboard starts and stops, and verified saved predictions from a fresh process. The stability result for seed 17 came from the offline dashboard run.
- Built a PyInstaller GitHub Actions matrix for Linux x86-64, Linux ARM64, Windows x86-64, and macOS ARM64. The workflow runs on demand or on version tags and packages a binary only after it finishes a TinyStories training job. A local Linux x86-64 build and smoke test were completed. The matrix describes the configured hosted build targets.
- Built and checked the standalone Linux ARM64 executable locally with **PEX 2.106.0**, **Science 0.21.0**, a bundled **CPython 3.13.18** runtime, and the checksum-pinned ARM64 PyTorch CPU wheel. The archive was about 245 MiB. First launch populates a user runtime cache. ARM64 emulation using Debian 13 confirmed both the fixture update and a real TinyStories LoRA step over TCP, with the server committing each update. The TinyStories job uploaded 16 KiB of adapter tensors in the test.
- The Debian ARM64 runs established a Linux emulation baseline. Android deployment now uses the `stories-llama` source client in native Termux, with physical verification tracked in `DEVICE-01`.

[CPU stability workflow](.github/workflows/stability.yml), [Binary workflow](.github/workflows/client-binary.yml), [Packaging guide](#standalone-tcp-client), [Android guide](#run-the-arm64-client-on-android-with-termux)

### Commands and evidence for report writing

From the repository root, install the package in a virtual environment before using these entry points. See [setup and operation](#setup-and-operation) for data and dependency preparation, parameters, and output locations.

```sh
# Deterministic simulator and basic Flower application
PYTHONPATH=scripts python -m fedlora.run --ticks 8
flwr run ./scripts --stream --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0"

# Dashboard and standalone inference
python -m fedlora.dashboard
python -m fedlora.inference --checkpoint outputs/lan/global-adapter.npz

# Standalone TCP server and a seeded local roster in separate terminals
python -m fedlora.distributed.server --port 5100 --min-clients 3
python -m fedlora.demos.random_clients --port 5100 --count 3 --seed 17

# Public-data classification demo
python -m fedlora.demos.massive --clients 3 --rounds 6 --method compact

# Core matched comparison and its summary
python -m fedlora.matched_study --output outputs/matched-fp32
python -m fedlora.matched_report outputs/matched-fp32
```

| Material | Best evidence to use |
| --- | --- |
| Main aggregation comparison and loss curves | [Matched full-holdout results](outputs/matched-fp32/results.md), [Comparison chart](outputs/matched-fp32/comparison.png), [Rank-spread chart](outputs/matched-fp32/rank-spread.png) |
| Reliability, participation and fairness | [Dropout sweep](outputs/dropout-sweep/summary.json), [Live Flower results](outputs/live-flower/summary.json), [Policy results](outputs/policy-ablation/results.md), [Clipping confirmation chart](outputs/clipping-confirmation/confirmation.png) |
| Efficiency measurements | [Precision report](outputs/matched-precision/results.md), [Client cost plot](outputs/matched-precision/client-cost.png), [Server cost metrics](outputs/matched-fp32/system-profile.json) |
| Cross-task reuse and knowledge transfer | [MASSIVE demo and controls](#massive-intent-classification-with-bert-tiny), [Seed 17](outputs/stability/offline-dashboard/massive/20261206-173703-f60282/results.json), [Seed 23](outputs/stability/massive-23/results.json), [Seed 41](outputs/stability/massive-41/results.json) |
| Interface and running system | [Training console](outputs/dashboard-preview.png), [Chat preview](outputs/dashboard-chat-preview.png), [Standalone inference preview](outputs/standalone-inference-preview.png), [Demo launch instructions](#run-a-demo) |
| Text, numbers and code provenance | [Main source and run guide](#setup-and-operation), [Study runners and reports](scripts/fedlora), [Regression suite](tests), [Deployment guide](#run-the-arm64-client-on-android-with-termux) |

The `outputs/` links refer to generated evidence in the project workspace. See the [experiment instructions](#reproduce-the-experiments) for current commands and the revision containing retired tools.
