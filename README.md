# Federated LoRA

Train a shared model across devices that keep their training data local.
Clients train and upload LoRA adapters. The server can combine updates from
clients with different adapter ranks and training speeds. The project
supports independent TCP clients and Flower simulations.

Federated LoRA is in feature freeze. Current work focuses on bug fixes,
usability, documentation, and release verification. See the
[freeze status](STATE.md#feature-freeze) for verified workflows and open checks.
For the complete conceptual and technical reference, see [PROJECT.md](PROJECT.md).
For a judge-facing walkthrough, see [DEMO.md](DEMO.md).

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

In the [training console](http://127.0.0.1:8765), the default model is
**TinyStories LLaMA · 15M**. For a download-free check, go to **Run settings**,
select **Fixture smoke test**, then click **Start run**. The dashboard starts
its five local Flower clients. Chat and training launched from the console reuse
the prepared cache in `outputs/hf-cache` when `HF_HOME` is unset. For a pinned
Linux x86-64 environment, follow the
[CPU setup guide](AGENTS.md#reproduce-the-cpu-demo-environment).

Both the TinyStories LLaMA and Massive dashboards show validation by adapter version
and client steps, uploads, and upload volume over time. Use the chart
selectors to choose a metric or inspect one device.

Use **Next run** on the TinyStories LLaMA dashboard to select the model, aggregation method,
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
version, start the dashboard and open [Massive](http://127.0.0.1:8765/#massive).
See the [MASSIVE guide](STATE.md#massive-intent-classification-with-bert-tiny)
for saved adapters, results, and offline runs.

## Run TCP training

Start the dashboard-controlled server with one port. The command opens with
TinyStories LLaMA 15M selected; for the NumPy-only fixture, choose **Linear LoRA
fixture** in the model menu:

```sh
PYTHONPATH=scripts python -m fedlora.server --port 5100
```

The command starts the console and prefills the port. Open
[http://127.0.0.1:8765/#local-tcp](http://127.0.0.1:8765/#local-tcp), configure
the model and data, then click **Start server**. The server binds to
`0.0.0.0:5100` and treats every connection the same. Local simulated clients in
**Client roster** connect when training starts; network devices can join this
machine's LAN address at any time while the server is running. New clients take
part in later rounds or buffered dispatches. While the server is active,
**Add simulated client** launches another local client into the same run using
the default profile. Click **Stop server** to finish training and save the final
artifacts.

Each client can bring its own `--train-file`. If it connects without one, it
requests a training shard from the server's dataset directory, which is served
in order from the available `client-*.jsonl` files. A client that uses its
configured **Jobs per client** stays connected and waits for the server to stop.
The dashboard shows active client connections without requiring a preconfigured total.
A network client with its own data uses:

```sh
python -m fedlora.distributed.client --host 192.168.1.20 --port 5100 \
  --id phone --train-file client-001.jsonl --llama-bundle /path/to/bundle
```

If the server has a dataset directory, omit `--train-file` to request a shard.

When prepared assets exist, the dashboard prefills the validation JSONL, its
LLaMA source and bundle, and the client-shard directory. In this checkout the
default validation file and dataset directory are
`outputs/cold-start/shards/validation.jsonl` and `outputs/cold-start/shards`.

Select the starting demo with `--demo`:

```sh
PYTHONPATH=scripts python -m fedlora.server --port 5100 --demo tinystories
PYTHONPATH=scripts python -m fedlora.server --port 5100 --demo massive
```

`tinystories` is the default and opens the **TinyStories LLaMA** TCP server
view with **TinyStories LLaMA · 15M** as the default model. `massive` opens the
**Massive** dashboard with its own run controls. GPT-Neo remains available as a
model inside the TinyStories LLaMA view; `--demo` accepts only `tinystories` or
`massive`. The Massive demo runs its own local TCP workers and still needs the
training extras and cached model/data.

The lower-level `fedlora.distributed.server` CLI remains available for scripted
runs. See the [TCP dashboard guide](STATE.md#start-tcp-training-from-the-dashboard)
for model inputs and saved files.

## Set up a server

The server owns the model and aggregates client updates. The dashboard starts
and configures it. Run the server command from the repository root; the only
required option is the TCP port that clients will use. The training server binds
to `0.0.0.0`, so allow that TCP port in the firewall.

### Server on Linux

Install Git and Python 3.11–3.13. On Debian or Ubuntu, check the Python version
before creating the environment.

```sh
python3 --version
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip

git clone <repo-url> federated-lora
cd federated-lora
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

Continue only if `python3 --version` reports 3.11–3.13; install a supported
Python first if it does not. For a fixture server, install only NumPy, start the
dashboard-controlled server, and select **Linear LoRA fixture** as the model:

```sh
python -m pip install 'numpy>=2.0.2,<3'
PYTHONPATH=scripts python -m fedlora.server --port 5100
```

For Flower runs, model training, and chart reports, install the full server
environment and then start the same server:

```sh
python -m pip install -e './scripts[training,report]'
python -m fedlora.server --port 5100
```

Open [http://127.0.0.1:8765/#local-tcp](http://127.0.0.1:8765/#local-tcp),
configure the model and data, and click **Start server**. Local simulated
clients and network devices connect to the same listener. If the server uses
UFW, allow the port with `sudo ufw allow 5100/tcp`.

### Server on WSL

On Windows, install WSL and Ubuntu from an elevated PowerShell:

```powershell
wsl --install -d Ubuntu
```

Restart if prompted, open the Ubuntu terminal, and install the prerequisites and
checkout inside the WSL filesystem:

```sh
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
python3 --version

git clone <repo-url> "$HOME/federated-lora"
cd "$HOME/federated-lora"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

Continue only if the Python version is 3.11–3.13. For a fixture server, install
NumPy, start the dashboard-controlled server, and select **Linear LoRA fixture**
as the model:

```sh
python -m pip install 'numpy>=2.0.2,<3'
PYTHONPATH=scripts python -m fedlora.server --port 5100
```

For Flower runs, model training, and chart reports:

```sh
python -m pip install -e './scripts[training,report]'
python -m fedlora.server --port 5100
```

Open [http://127.0.0.1:8765/#local-tcp](http://127.0.0.1:8765/#local-tcp) from
Windows and use the TCP server view. WSL2 uses NAT networking by default, so a
server inside WSL is not automatically reachable from other devices. Local
clients in the same WSL distribution can use `127.0.0.1`. For LAN clients, run
the server on native Linux, or use mirrored networking on recent Windows 11 by
adding this to `%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
networkingMode=mirrored
```

Then run `wsl --shutdown` in PowerShell, restart Ubuntu, and allow TCP `5100` in
Windows Firewall. On older WSL versions, configure port forwarding or run the
server on native Linux.

## Set up clients

A source client needs the repository, Python 3.11–3.13, and NumPy for the
fixture. It does not need the server's dashboard or model-training extras. Each
client uses a unique `--id`; replace `192.168.1.20` below with the server's LAN
address, or use `127.0.0.1` when both run on the same machine or WSL
distribution. The examples enable `--web-ui`; omit it for a terminal-only
client. Clients connect outbound to TCP port `5100`.

### Client on Linux

Install Git and Python, clone the repository, and create a NumPy environment:

```sh
python3 --version
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip

git clone <repo-url> federated-lora
cd federated-lora
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=2.0.2,<3'
```

Continue only if `python3 --version` reports 3.11–3.13. Start the client and
open [http://127.0.0.1:8766](http://127.0.0.1:8766) in the browser:

```sh
PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui \
  --host 192.168.1.20 --port 5100 --id linux-client --rank 2 --steps 1
```

The browser shows the upload acknowledgement after you select **Start client**.
Model clients need additional data and model files; see the
[client command reference](STATE.md#run-independent-clients-over-tcp).

### Client on WSL

Install WSL and Ubuntu from an elevated PowerShell, then open the Ubuntu
terminal:

```powershell
wsl --install -d Ubuntu
```

Install the prerequisites and checkout inside the WSL filesystem:

```sh
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
python3 --version

git clone <repo-url> "$HOME/federated-lora"
cd "$HOME/federated-lora"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=2.0.2,<3'
```

Continue only if the Python version is 3.11–3.13. Start the client:

```sh
PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui \
  --host 192.168.1.20 --port 5100 --id wsl-client --rank 2 --steps 1
```

Open the client controls at [http://localhost:8766](http://localhost:8766) from
Windows; WSL forwards loopback ports to the Windows host. If that does not open,
use the WSL distribution's IP address. Outbound connections to a LAN server work
normally without port forwarding.

### Client on Termux

Install Termux from [F-Droid](https://f-droid.org/packages/com.termux/) or the
[official releases](https://github.com/termux/termux-app/releases), not the
Play Store build. Install Termux's Python and NumPy packages, then verify the
architecture and Python version:

```sh
pkg update
pkg install -y python python-numpy git
dpkg --print-architecture
python --version
python -c 'import numpy; print(numpy.__version__)'
```

On ARM64 the architecture should be `aarch64`. The project's declared support
range is Python 3.11–3.13. Termux may currently provide Python 3.14; the source
fixture client can be started directly from the checkout with
`PYTHONPATH=scripts`, but Python 3.14 is outside the tested range and
`pip install -e` refuses it. Use a supported Python version for the installed
package and model-tokenizer paths.

If the NumPy check fails with a missing C++ symbol such as
`dlopen failed: cannot locate symbol "_ZNSt6__ndk113__hash_memoryEPKvm"`, the
NumPy extension and Termux's `libc++` are out of sync. Upgrade Termux and
reinstall the matching packages:

```sh
pkg update
pkg upgrade -y
pkg reinstall python-numpy
python -c 'import numpy; print(numpy.__version__)'
```

If the symbol error persists, run `pkg reinstall libc++ python`. If NumPy was
installed with pip, remove that copy first with
`python -m pip uninstall -y numpy` and then reinstall the Termux package. Keep
the sources in Termux private storage and name the checkout `federated-lora`:

```sh
git clone --depth 1 <repo-url> "$HOME/federated-lora"
cd "$HOME/federated-lora"
```

Start the fixture client while the phone and server are on the same Wi-Fi.
Use `--id` with two hyphens; `-id` is not accepted:

```sh
PYTHONPATH=scripts python -m fedlora.distributed.client --web-ui \
  --host 192.168.1.20 --port 5100 --id termux-01 --rank 2 --steps 1
```

Open [http://127.0.0.1:8766](http://127.0.0.1:8766) in the phone browser. For a
terminal-only run, omit `--web-ui`. The fixture client needs only Python and
NumPy. A LLaMA client additionally needs a tokenizer build for Android/Bionic;
see the [native Termux guide](STATE.md#run-the-arm64-client-on-android-with-termux)
for that path and for copying the model bundle and training shard.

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
