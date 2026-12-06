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
