"""Compatibility entry point for :mod:`fedlora.distributed.server`."""

from .distributed.server import Mailbox, TCPServer, main


if __name__ == "__main__":
    main()
