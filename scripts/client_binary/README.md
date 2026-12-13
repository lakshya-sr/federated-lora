# Standalone TCP client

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

See the [Android setup guide](ANDROID.md) for using the Linux ARM64 executable
inside Debian in Termux.

## Build and test locally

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

### Cross-build Linux ARM64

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

### Control a client in the browser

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

From source, start the same UI with `python -m fedlora.distributed.client --web-ui`.

### Build the lightweight LLaMA client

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

The server must run the [pretrained LLaMA profile](../fedlora/demos/README.md#pretrained-tinystories-llama-on-lightweight-clients).
On an ARM64 Android phone, run the Linux binary inside Debian as described
in the [Termux guide](ANDROID.md).

To smoke-test the archive on ARM64, run from the repository root. Pass
`--runner` with the path to an emulator launcher when testing on x86-64.

```sh
python scripts/client_binary/smoke.py outputs/client-arm64/stories-llama/fedlora-client \
  --model stories-llama --llama-source path/to/hf --llama-bundle path/to/bundle
```
