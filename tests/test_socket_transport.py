import base64
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from time import monotonic

import numpy as np

from fedlora import fixture
from fedlora.dolly import load_dolly, prepare_dolly
from fedlora.live import LiveSettings, Pending
from fedlora.simulation import Job, RunConfig
from fedlora.distributed.client import fetch_server_dataset
from fedlora.distributed.data import read_local_examples, split_for_devices
from fedlora.distributed.server import DatasetStore, Mailbox, TCPServer
from fedlora.distributed.protocol import TOKEN_ENV, Packet, RequestError, pack_adapter, read_packet, send_packet, socket_request


class SocketTransportTests(unittest.TestCase):
    def test_adapter_frame_round_trip_and_truncated_request(self):
        sender, receiver = socket.socketpair()
        with sender, receiver:
            matrix = np.arange(6, dtype=np.float32).reshape(3, 2)
            send_packet(sender, Packet({"kind": "result"}, {"test:a": matrix}))
            message = read_packet(receiver)
            self.assertEqual(message.fields, {"kind": "result"})
            np.testing.assert_array_equal(message.arrays["test:a"], matrix)
            sender.sendall(b"partial")
            sender.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                read_packet(receiver)

    def test_reconnected_client_retries_the_same_job_and_upload_is_applied_once(self):
        config = RunConfig(outages="none")
        mailbox = Mailbox({"model": "fixture"}, config, LiveSettings(5), 10, lambda event: None)
        with TCPServer(("127.0.0.1", 0), mailbox, os.environ.get(TOKEN_ENV, "")) as server:
            service = Thread(target=server.serve_forever)
            service.start()
            address = server.server_address
            identity = {"device": "phone", "session": "1" * 32}

            def exchange(kind, *, arrays=None, **fields):
                return socket_request(address, Packet({"kind": kind, **identity, **fields}, arrays or {})).fields

            try:
                registered = exchange("register", rank=4, examples=12, steps=2, delay=0, precision="fp32", has_shard=False)
                with self.assertRaisesRegex(RequestError, "already belongs"):
                    exchange("register", session="2" * 32, rank=4, examples=12, steps=2, delay=0, precision="fp32", has_shard=False)
                roster = mailbox.roster(1, 1, 0)
                profile = roster[registered["profile"]["client_id"]]
                job = Job(profile, 0, 0, fixture.initial_adapter(config.seed, profile.rank))
                task = Pending(profile.client_id, job, monotonic())
                key, = mailbox.dispatch([task])
                self.assertEqual(exchange("poll")["job"], key)
                self.assertEqual(exchange("register")["profile"], registered["profile"])
                self.assertEqual(exchange("poll")["job"], key)
                result = pack_adapter(fixture.train(job, config.seed))
                self.assertEqual(exchange("result", job=key, arrays=result, input_tokens=0, supervised_tokens=0, frozen_parameter_bytes=0)["kind"], "ack")
                self.assertEqual(exchange("result", job=key, arrays=result)["kind"], "ignored")
                arrival, = mailbox.collect({key: task})
                self.assertIsNotNone(arrival.result)
                self.assertEqual(mailbox.collect({key: task}), [])

                expired = Pending(profile.client_id, job, monotonic() - 6)
                expired_key, = mailbox.dispatch([expired])
                self.assertEqual(exchange("result", job=expired_key, arrays=result)["kind"], "ignored")
                self.assertEqual(mailbox.collect({expired_key: expired}), [])

                in_flight = Pending(profile.client_id, job, monotonic())
                leave_key, = mailbox.dispatch([in_flight])
                self.assertEqual(exchange("poll")["job"], leave_key)
                self.assertEqual(exchange("leave")["kind"], "ack")
                left, = mailbox.collect({leave_key: in_flight})
                self.assertEqual(left.status, "disconnected")
                self.assertEqual(exchange("result", job=leave_key, arrays=result)["kind"], "ignored")
                self.assertEqual(exchange("poll")["kind"], "done")
                self.assertEqual(mailbox.dispatch([in_flight]), [""])
            finally:
                server.shutdown()
                service.join()

    def test_dataset_store_serves_chunks_before_registration(self):
        content = b"x" * (96 * 1024 + 50)
        with tempfile.TemporaryDirectory() as directory:
            shards = Path(directory)
            (shards / "client-001.jsonl").write_bytes(content)
            mailbox = Mailbox(
                {"model": "tinystories"}, RunConfig(outages="none"), LiveSettings(5), 10, lambda event: None,
                requires_local_data=True, dynamic=True, datasets=DatasetStore(shards),
            )
            with TCPServer(("127.0.0.1", 0), mailbox, "") as server:
                service = Thread(target=server.serve_forever)
                service.start()
                try:
                    address = server.server_address
                    hello = socket_request(address, Packet({"kind": "hello"})).fields
                    self.assertTrue(hello["dataset"])
                    self.assertEqual(hello["options"]["model"], "tinystories")
                    identity = {"device": "phone", "session": "a" * 32}
                    started = socket_request(address, Packet({"kind": "dataset-start", **identity})).fields
                    self.assertEqual(started["bytes"], len(content))
                    chunks = []
                    offset = 0
                    while offset < len(content):
                        reply = socket_request(
                            address,
                            Packet({"kind": "dataset-chunk", **identity, "shard": started["shard"], "offset": offset}),
                        ).fields
                        chunk = base64.b64decode(reply["data"])
                        self.assertEqual(reply["next"], offset + len(chunk))
                        chunks.append(chunk)
                        offset = reply["next"]
                    self.assertEqual(b"".join(chunks), content)
                finally:
                    server.shutdown()
                    service.join()

    def test_client_downloads_a_dataset_shard(self):
        rows = [
            {"instruction": f"Question {index}", "context": "", "response": "An answer.",
             "category": "general_qa"}
            for index in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            shards = Path(directory)
            (shards / "client-001.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
            )
            mailbox = Mailbox(
                {"model": "tinystories"}, RunConfig(outages="none"), LiveSettings(5), 10, lambda event: None,
                requires_local_data=True, dynamic=True, datasets=DatasetStore(shards),
            )
            with TCPServer(("127.0.0.1", 0), mailbox, "") as server:
                service = Thread(target=server.serve_forever)
                service.start()
                try:
                    options, data = fetch_server_dataset(
                        server.server_address, "phone", "b" * 32, reconnect_timeout=5, poll_interval=0.05,
                    )
                finally:
                    server.shutdown()
                    service.join()
            self.assertEqual(options["model"], "tinystories")
            self.assertEqual(len(data.rows), len(rows))

    def test_exported_training_shards_exclude_every_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps({
                "instruction": f"Question {index}", "response": "A sample answer.",
                "context": "", "category": "general_qa",
            }) + "\n" for index in range(100)))
            prepared = root / "prepared"
            prepare_dolly(prepared, source=source, seed=17, alpha=0.5, global_fraction=0.1, client_fraction=0.1)
            data = load_dolly(prepared)
            output = root / "shards"
            sizes = split_for_devices(prepared, output, 7, 17)
            shards = [read_local_examples(path).rows for path in sorted(output.glob("client-*.jsonl"))]
            self.assertEqual(tuple(map(len, shards)), sizes)
            expected_train = {data.rows[index] for split in data.clients for index in split.train}
            exported_train = [row for shard in shards for row in shard]
            self.assertEqual(len(exported_train), len(expected_train))
            self.assertEqual(set(exported_train), expected_train)
            holdout = read_local_examples(output / "validation.jsonl", validation=True)
            self.assertEqual(set(holdout.rows), {data.rows[index] for index in data.global_validation})
            self.assertTrue(expected_train.isdisjoint(holdout.rows))
