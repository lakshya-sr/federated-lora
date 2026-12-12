"""Run llama.cpp's adapter CLI with a shared Python import cache."""

import json
import os
import runpy
import sys
from pathlib import Path


def main():
    script = Path(sys.argv[1])
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)]

    # Keep all converter output in the server logs, including native stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        runpy.run_path(str(script))
        for request in sys.stdin:
            sys.argv = [str(script), *json.loads(request)]
            try:
                runpy.run_path(str(script), run_name="__main__")
            except SystemExit as error:
                if error.code not in (None, 0):
                    raise
            print("ok", file=replies, flush=True)


if __name__ == "__main__":
    main()
