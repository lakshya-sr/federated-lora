# Run the ARM64 client on Android with Termux

Keep the training server on your computer. The phone runs one CPU client
and connects to the server over your local network.

## 1. Install Termux and Debian

Install Termux from [F-Droid](https://f-droid.org/packages/com.termux/) or
the [official Termux releases](https://github.com/termux/termux-app/releases).
Open Termux and run:

```sh
pkg update
pkg install proot-distro
dpkg --print-architecture
proot-distro install debian:trixie-slim --name debian
```

The architecture command should print `aarch64`. Debian runs in Termux using
[PRoot-Distro](https://github.com/termux/proot-distro#quick-start).

## 2. Copy and unpack the client

For the lightweight `stories-llama` client, use
`fedlora-stories-llama-client-linux-arm64.tar` in the commands below. After
the fixture check, follow the [LLaMA launch instructions](README.md#build-the-lightweight-llama-client)
with a local model bundle and JSONL shard.

Download `fedlora-client-linux-arm64.tar` to the phone's **Downloads** folder.
Allow about 2 GiB of free storage for Debian, the archive copies, and the
runtime cache created by the first launch.
In Termux, run the following and allow storage access when prompted:

```sh
termux-setup-storage
mkdir -p "$HOME/fedlora-transfer"
cp "$HOME/storage/downloads/fedlora-client-linux-arm64.tar" "$HOME/fedlora-transfer/"
proot-distro login debian --bind "$HOME/fedlora-transfer:/mnt/fedlora"
```

Run these commands **inside Debian**. Keep the executable in Debian's home
directory so it can run from private storage.

```sh
mkdir -p "$HOME/fedlora"
cd "$HOME/fedlora"
tar -xf /mnt/fedlora/fedlora-client-linux-arm64.tar
./fedlora-client --help
```

## 3. Start a one-client test on the computer

Connect the computer and phone to the same Wi-Fi. From the repository root
on the computer, with the project Python environment active, run:

```sh
mkdir -p outputs
python -m fedlora.distributed.server --listen 0.0.0.0 --port 5100 \
  --model fixture --min-clients 1 --max-clients 1 --ticks 1 \
  --join-timeout 180 --reply-timeout 180 --events outputs/android-fixture.jsonl
```

The server waits for a client. On the phone in Debian, replace
`192.168.1.20` with the **computer's Wi-Fi IP**:

```sh
cd "$HOME/fedlora"
./fedlora-client --host 192.168.1.20 --port 5100 \
  --id android-01 --rank 2 --steps 1 --reconnect-timeout 60
```

The phone prints an `upload` event and the server should finish at adapter
version 1. If the connection times out, verify the address and that the
computer's firewall allows TCP port 5100 from your local network. Some guest
Wi-Fi networks block communication between devices.

## 4. Run TinyStories

On the computer, start a [TinyStories server](../../README.md#train-tinystories-with-separate-shards)
with its own validation file. Copy a Dolly JSONL training shard to the
phone's Debian home directory. You can move the shard through the same
`/mnt/fedlora` binding used for the client archive. From `$HOME/fedlora`,
use the same client command and add `--train-file client-001.jsonl` with the
shard in that directory. TinyStories uses the pinned model from the
Hugging Face cache or downloads it on first use.
