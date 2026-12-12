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

## Pretrained TinyStories LLaMA on lightweight clients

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

python -m fedlora.distributed.server --model stories-llama --method fedit \
  --validation-file shards/validation.jsonl --llama-source path/to/hf \
  --llama-bundle path/to/bundle --llama-adapters outputs/llama-run

PYTHONPATH=scripts python -m fedlora.distributed.client --id device-a \
  --train-file shards/client-001.jsonl --llama-bundle path/to/bundle
```

Start the second client using its own ID and shard. The server publishes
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
