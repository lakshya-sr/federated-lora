"""Generate text with the newest complete GGUF adapter for this pretrained base."""

import argparse
import ctypes
import json
import os
from functools import cache
from pathlib import Path
from threading import Lock


@cache
def _llama_runtime():
    from llama_cpp import Llama

    # A standalone llama.cpp Linux release loads CPU backends from shared objects.
    override = os.environ.get("LLAMA_CPP_LIB_PATH")
    if override:
        ggml_path = Path(override) / "libggml.so"
        if ggml_path.is_file():
            lib = ctypes.CDLL(str(ggml_path))
            load_backends = getattr(lib, "ggml_backend_load_all_from_path", None)
            if load_backends is not None:
                load_backends.argtypes = [ctypes.c_char_p]
                load_backends.restype = None
                load_backends(os.fsencode(override))
    return Llama


class Generator:
    def __init__(self, bundle: Path, adapters: Path, context: int | None = None):
        config = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        limit = config["max_position_embeddings"]
        self.context = limit if context is None else context
        if not 1 <= self.context <= limit:
            raise ValueError(f"context must be between 1 and {limit}")
        self.bundle, self.adapters = bundle, adapters
        self.base = json.loads((bundle / "base.json").read_text(encoding="utf-8"))["weights_sha256"]
        self.model, self.version = None, None
        self.lock = Lock()

    def generate(self, prompt, *, max_new_tokens=64, temperature=0.8, top_p=0.95, top_k=40):
        with self.lock:
            latest = json.loads((self.adapters / "latest.json").read_text(encoding="utf-8"))
            if latest["base_sha256"] != self.base:
                raise ValueError("adapter was published for a different pretrained base")
            version = int(latest["version"])
            if version != self.version:
                previous = self.model
                self.model = _llama_runtime()(
                    model_path=str(self.bundle / "base.gguf"),
                    lora_path=str(self.adapters / f"version-{version}" / "global_lora.gguf"),
                    lora_scale=1.0, n_ctx=self.context, verbose=False,
                )
                self.version = version
                if previous is not None:
                    previous.close()
            response = self.model(prompt, max_tokens=max_new_tokens, temperature=temperature,
                                  top_p=top_p, top_k=top_k)
            return {"version": self.version, "text": response["choices"][0]["text"]}

    def close(self):
        with self.lock:
            if self.model is not None:
                self.model.close()
                self.model, self.version = None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--context", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("prompt")
    args = parser.parse_args()
    generator = Generator(args.bundle, args.adapters, args.context)
    try:
        print(json.dumps(generator.generate(
            args.prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_p=args.top_p, top_k=args.top_k,
        )))
    finally:
        generator.close()


if __name__ == "__main__":
    main()
