# Federated LoRA

Train a shared model across devices that keep their training data local.
Clients train and upload LoRA adapters. The server can combine updates from
clients with different adapter ranks and training speeds. The project
supports independent TCP clients and Flower simulations.

Federated LoRA is in feature freeze. Current work focuses on bug fixes,
usability, documentation, and release verification. See the
[freeze status](STATE.md#feature-freeze) for verified workflows and open checks.

## Quick start

From the repository root, use Python 3.11–3.13. The quickest run starts
one TCP server and three local client processes. It uses a small NumPy
fixture and needs no model or dataset downloads.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=2.0.2,<3'
PYTHONPATH=scripts python -m fedlora.demos --clients 3 --ticks 2 --dropout-rate 0
```

The command prints the run directory, which contains `events.jsonl` with
client uploads and server commits.

## Open the training dashboard

In the activated environment, install the project with its Flower runtime.

```sh
python -m pip install -e ./scripts
python -m fedlora.dashboard
```

In the [training console](http://127.0.0.1:8765), go to **Run settings**, select
**Fixture smoke test**, then click **Start run**. The dashboard starts
its five local Flower clients. Chat and training launched from the console reuse
the prepared cache in `outputs/hf-cache` when `HF_HOME` is unset. For a pinned
Linux x86-64 environment, follow the
[CPU setup guide](AGENTS.md#reproduce-the-cpu-demo-environment).

Both the training overview and MASSIVE show validation by adapter version
and client steps, uploads, and upload volume over time. Use the chart
selectors to choose a metric or inspect one device.

Use **Next run** on the overview to select the model, aggregation method,
and execution mode. **Seeded trace** applies reproducible delays and dropped
uploads to real client training. **Live arrivals** processes replies as they
arrive, so faster clients can continue while slower clients train. **Auto**
selects a method from the roster and execution mode. Choose **TinyStories
LLaMA · 15M** and use **Advanced settings** to check the pretrained source
directory and exported bundle. [Flower CLI and routing rules](STATE.md#automatic-aggregation-in-flower)

### Run MASSIVE intent classification

Install the training dependencies, then run BERT-Tiny on Amazon MASSIVE.

```sh
python -m pip install -e './scripts[training]'
python -m fedlora.demos.massive --clients 3 --rounds 1
```

The first run downloads the model and English dataset. For the browser
version, start the dashboard and open [MASSIVE intents](http://127.0.0.1:8765/#massive).
See the [MASSIVE guide](STATE.md#massive-intent-classification-with-bert-tiny)
for saved adapters, results, and offline runs.

## Run local TCP clients

Open **Local TCP** in the training dashboard to start a loopback server and a
custom roster of local clients. The default roster has three clients. Set
each client's ID, rank, steps, precision, reply delay, and dropout. Select a
model and aggregation method in **Server configuration**, then click
**Start run**. The view shows registration, uploads, and adapter versions,
and lets you download the run configuration and events.
See the [Local TCP dashboard guide](STATE.md#launch-local-tcp-clients-from-the-dashboard)
for model inputs and saved files.

With a fixture server already listening on port 5100, launch three clients
from the repository root.

```sh
PYTHONPATH=scripts python -m fedlora.demos.random_clients --port 5100 --count 3 --seed 17
```

The seed makes the ranks, steps, and reply delays reproducible. See the
[two-terminal fixture example](STATE.md#run-independent-clients-over-tcp)
for the matching server command, or
[launch specific LLaMA clients with separate shards](STATE.md#launch-local-tinystories-llama-clients).

## Connect a TCP client from another device

Install NumPy on both devices using the quick-start setup. Run the following
from the repository root on the server. The server waits for one fixture client.

```sh
PYTHONPATH=scripts python -m fedlora.distributed.server --model fixture \
  --listen 0.0.0.0 --port 5100 --min-clients 1 --max-clients 1 --ticks 1 --join-timeout 180
```

On the client device, run the following from its copy of the repository.
Replace `192.168.1.20` with the server's LAN address.

```sh
PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui \
  --host 192.168.1.20 --port 5100 --id device-a --rank 2 --steps 1
```

Open the [client controls](http://127.0.0.1:8766) on the client device and
select **Start client**. The browser shows the upload acknowledgement.
Omit `--web-ui` to start training directly in the terminal. Use the plain
TCP connection on a trusted network.

## Compare aggregation methods

The benchmark runs every registered method across shared conditions: clean,
random, correlated, and bursty upload loss, delayed replies, skewed client
weights, and mixed ranks. It records final quality, convergence, upload bytes,
and per-condition winners, then writes charts and a Markdown report. Fixed-rank
methods are skipped only in the mixed-rank condition.

Install the report extra for charting, then run the fast fixture matrix.

```sh
python -m pip install -e './scripts[report]'
python -m fedlora.aggregation_study
```

The default writes to `outputs/aggregation-benchmark`. Use `--methods`,
`--conditions`, `--seeds`, `--ticks`, and `--model` to change the matrix.
Re-running with the same settings resumes completed cells; `--force` reruns
them and `--no-charts` skips charting. For language-model measurements, pass a
prepared backend with `--model`, `--dataset-dir`, and its evaluation options.

## Train with model weights

- [TinyStories LLaMA](STATE.md#pretrained-tinystories-llama-on-lightweight-clients) prepares a shared base bundle and trains with NumPy and Tokenizers on TCP clients. The server publishes adapters in NPZ and GGUF.
- [TinyStories GPT-Neo](STATE.md#train-tinystories-with-separate-shards) uses local Dolly training shards and PyTorch.
- [Native Termux](STATE.md#run-the-arm64-client-on-android-with-termux) describes the Android source client. A Bionic-compatible Tokenizers build and a physical-phone training run are pending.

See [STATE.md](STATE.md) for the full run guide and results, [AGENTS.md](AGENTS.md)
for contributor setup, and [TASKS.md](TASKS.md) for open work.
