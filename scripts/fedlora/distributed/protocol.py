"""Length-prefixed JSON and float32 matrices for the standalone TCP runners."""

import json
import os
import socket
import struct
from dataclasses import dataclass, field

import numpy as np

from ..adapters import Adapter, Factors


HEADER = struct.Struct("!II")
WIRE_VERSION = 1
CONTROL_LIMIT = 256 * 1024
ARRAY_LIMIT = 16 * 1024 * 1024
TOKEN_ENV = "FEDLORA_SOCKET_TOKEN"


@dataclass
class Packet:
    fields: dict
    arrays: dict[str, np.ndarray] = field(default_factory=dict)


class RequestError(ValueError):
    """A peer rejected a complete request."""


def integer(fields: dict, name: str, lower: int, upper: int) -> int:
    value = fields.get(name)
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer between {lower} and {upper}")
    return value


def _read_exact(sock: socket.socket, size: int) -> bytearray:
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        count = sock.recv_into(remaining)
        if not count:
            raise EOFError("connection closed before a complete frame arrived")
        remaining = remaining[count:]
    return data


def send_packet(sock: socket.socket, packet: Packet) -> None:
    matrices = {
        key: np.ascontiguousarray(value, dtype="<f4")
        for key, value in packet.arrays.items()
    }
    sizes = [(key, *matrix.shape) for key, matrix in matrices.items()]
    metadata = json.dumps({"fields": packet.fields, "arrays": sizes}, allow_nan=False).encode()
    length = sum(matrix.nbytes for matrix in matrices.values())
    if len(metadata) > CONTROL_LIMIT or length > ARRAY_LIMIT:
        raise ValueError("packet exceeds the transport size limit")
    sock.sendall(HEADER.pack(len(metadata), length) + metadata)
    for matrix in matrices.values():
        sock.sendall(memoryview(matrix).cast("B"))


def read_packet(sock: socket.socket) -> Packet:
    size, length = HEADER.unpack(_read_exact(sock, HEADER.size))
    if not 0 < size <= CONTROL_LIMIT or length > ARRAY_LIMIT:
        raise ValueError("invalid packet size")
    metadata = json.loads(_read_exact(sock, size))
    if (
        not isinstance(metadata, dict) or not isinstance(metadata.get("fields"), dict)
        or not isinstance(metadata.get("arrays"), list) or len(metadata["arrays"]) > 4096
    ):
        raise ValueError("invalid packet header")

    layouts = {}
    total = 0
    for entry in metadata["arrays"]:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("invalid matrix description")
        key, rows, columns = entry
        if (
            not isinstance(key, str) or not 1 <= len(key) <= 300 or key in layouts
            or type(rows) is not int or not 1 <= rows <= 4096
            or type(columns) is not int or not 1 <= columns <= 4096
        ):
            raise ValueError("invalid matrix name or dimensions")
        layouts[key] = (total, rows, columns)
        total += rows * columns * 4
    if total != length:
        raise ValueError("matrix dimensions do not match packet length")
    body = _read_exact(sock, length)
    return Packet(metadata["fields"], {
        key: np.frombuffer(body, dtype="<f4", count=rows * columns, offset=offset).reshape(rows, columns)
        for key, (offset, rows, columns) in layouts.items()
    })


def socket_request(address: tuple[str, int], packet: Packet, timeout: float = 5) -> Packet:
    with socket.create_connection(address, timeout=timeout) as sock:
        send_packet(sock, Packet({"wire": WIRE_VERSION, "token": os.environ.get(TOKEN_ENV, ""), **packet.fields}, packet.arrays))
        reply = read_packet(sock)
    if reply.fields.get("kind") == "error":
        raise RequestError(reply.fields.get("message", "server rejected the request"))
    return reply


def pack_adapter(adapter: Adapter, *, only_b: bool = False) -> dict[str, np.ndarray]:
    return {
        f"{name}:{side}": getattr(pair, side)
        for name, pair in adapter.items()
        for side in (("b",) if only_b else ("a", "b"))
    }


def unpack_adapter(arrays: dict[str, np.ndarray], *, shared_a: Adapter | None = None) -> Adapter:
    if shared_a is not None:
        if arrays.keys() != {f"{name}:b" for name in shared_a}:
            raise ValueError("expected exactly the B matrices of the shared basis")
        return {name: Factors(pair.a, arrays[f"{name}:b"]) for name, pair in shared_a.items()}
    names = {key.removesuffix(":a") for key in arrays if key.endswith(":a")}
    if not names or arrays.keys() != {f"{name}:{side}" for name in names for side in ("a", "b")}:
        raise ValueError("expected complete A/B matrix pairs")
    return {name: Factors(arrays[f"{name}:a"], arrays[f"{name}:b"]) for name in sorted(names)}
