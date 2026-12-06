"""Entry point for the packaged TCP client."""

from multiprocessing import freeze_support


if __name__ == "__main__":
    freeze_support()
    from fedlora.distributed.client import main

    main()
