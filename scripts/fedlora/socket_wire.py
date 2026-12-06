"""Compatibility entry point for :mod:`fedlora.distributed.protocol`."""

from .distributed.protocol import TOKEN_ENV, Packet, RequestError, integer, pack_adapter, read_packet, send_packet, socket_request, unpack_adapter
