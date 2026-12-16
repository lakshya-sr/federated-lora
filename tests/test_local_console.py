import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fedlora.dashboard import RunManager, handler_for
from fedlora.distributed.local_console import validate


class LocalConsoleTests(unittest.TestCase):
    def test_validates_unique_clients_and_normalizes_fixed_ranks(self):
        root = Path.cwd()
        config = validate({"server": {"model": "fixture", "method": "fedit"}, "clients": [{"rank": 4}, {"rank": 16}]}, root)
        self.assertEqual([client["rank"] for client in config["clients"]], [8, 8])
        for payload, message in (
            ({"server": {"model": "fixture"}, "clients": [{"id": "same"}, {"id": "same"}]}, "appears more than once"),
            ({"server": {"model": "fixture"}, "clients": [{"steps": False}]}, "Steps"),
            ({"server": {"model": "fixture"}, "clients": [{"precision": "nf4"}]}, "fp32"),
            ({"server": {"model": "tinystories", "validation-file": "missing.jsonl"}}, "existing file"),
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, message):
                validate(payload, root)

    def test_accepts_dynamic_servers_and_dataset_fallbacks(self):
        root = Path.cwd()
        config = validate({"server": {"model": "fixture", "port": 5123}, "clients": []}, root)
        self.assertEqual(config["clients"], [])
        self.assertEqual(config["server"]["port"], 5123)
        with self.assertRaisesRegex(ValueError, "Send server settings"):
            validate({"mode": "remote", "server": {"port": 5123}, "clients": []}, root)

        from fedlora.distributed.local_console import options
        default_options = options()
        self.assertEqual(default_options["server"]["model"], "stories-llama")
        self.assertNotIn("mode", default_options)
        self.assertEqual(options({"port": 5123})["server"]["port"], 5123)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "validation.jsonl").write_text("{}\n", encoding="utf-8")
            shards = root / "shards"
            shards.mkdir()
            (shards / "client-001.jsonl").write_text("{}\n", encoding="utf-8")
            fallback = validate({
                "server": {"model": "tinystories", "validation-file": "validation.jsonl", "dataset-dir": "shards"},
                "clients": [{"id": "c1", "train-file": ""}],
            }, root)
            self.assertEqual(fallback["clients"][0]["train-file"], "")
            with self.assertRaisesRegex(ValueError, "training JSONL or the server dataset directory"):
                validate({
                    "server": {"model": "tinystories", "validation-file": "validation.jsonl"},
                    "clients": [{"id": "c1", "train-file": ""}],
                }, root)
            with self.assertRaisesRegex(ValueError, r"client-\*\.jsonl"):
                validate({
                    "server": {"model": "tinystories", "validation-file": "validation.jsonl", "dataset-dir": "empty"},
                    "clients": [],
                }, root)

    def test_dashboard_launches_the_configured_tcp_roster(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(app, Path(directory), "unused", "unused")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                address = f"http://127.0.0.1:{server.server_port}"

                def api(path, payload=None):
                    data = json.dumps(payload).encode() if payload is not None else None
                    with urlopen(Request(address + path, data=data, headers={"Content-Type": "application/json"}),
                                 timeout=5) as response:
                        return response.status, json.load(response)

                try:
                    with urlopen(address + "/", timeout=5) as response:
                        page = response.read()
                        self.assertIn(b'href="#local-tcp"', page)
                        self.assertIn(b'id="tcp-title">TCP server<', page)
                        self.assertIn(b'name="dataset-dir"', page)
                        self.assertNotIn(b'id="tcp-mode"', page)
                        self.assertNotIn(b'name="client-count"', page)
                    with self.assertRaises(HTTPError) as failure:
                        api("/api/local-tcp/run", {"clients": []})
                    self.assertEqual(failure.exception.code, 400)

                    clients = [{"id": f"worker-{rank}", "rank": rank, "steps": steps}
                               for rank, steps in ((2, 1), (8, 3), (16, 2))]
                    status, _ = api("/api/local-tcp/run", {"server": {"model": "fixture", "ticks": 1}, "clients": clients})
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 25
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        events = snapshot["events"]
                        if snapshot["run"]["status"] == "running" and sum(
                                row["event"] == "client-upload" for row in events) >= len(clients) and any(
                                row.get("version", 0) >= 1 and row["event"] in ("commit", "tick") for row in events):
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "running", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    registered = {row["device"]: (row["rank"], row["steps"])
                                  for row in events if row["event"] == "registered"}
                    self.assertEqual(registered, {row["id"]: (row["rank"], row["steps"]) for row in clients})
                    self.assertEqual({row["device"] for row in events if row["event"] == "client-upload"}, registered.keys())
                    status, _ = api("/api/local-tcp/stop", {})
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        if snapshot["run"]["status"] == "stopped":
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "stopped", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    self.assertEqual(events[-1]["event"], "final")
                    self.assertEqual(events[-1]["version"], 1)
                    self.assertEqual(api("/api/local-tcp/config")[1], snapshot["run"]["settings"])
                finally:
                    manager.close()
                    server.shutdown()
                    thread.join()

    def test_adds_a_simulated_client_while_the_server_runs(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(app, Path(directory), "unused", "unused")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                address = f"http://127.0.0.1:{server.server_port}"

                def api(path, payload=None):
                    data = json.dumps(payload).encode() if payload is not None else None
                    with urlopen(Request(address + path, data=data, headers={"Content-Type": "application/json"}),
                                 timeout=5) as response:
                        return response.status, json.load(response)

                try:
                    status, _ = api("/api/local-tcp/run", {
                        "server": {"model": "fixture", "method": "fedit", "ticks": 1},
                        "clients": [],
                    })
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        if any(row["event"] == "listening" for row in snapshot["events"]):
                            break
                        sleep(0.05)
                    self.assertTrue(any(row["event"] == "listening" for row in snapshot["events"]),
                                    "\n".join(snapshot["logs"][-20:]))
                    status, _ = api("/api/local-tcp/client", {})
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        events = snapshot["events"]
                        if any(row["event"] == "registered" and row["device"] == "sim-1" for row in events) and any(
                                row["event"] == "client-upload" and row["device"] == "sim-1" for row in events):
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "running", "\n".join(snapshot["logs"][-20:]))
                    self.assertTrue(any(row["event"] == "client-upload" and row["device"] == "sim-1"
                                        for row in snapshot["events"]))
                    with self.assertRaises(HTTPError) as failure:
                        api("/api/local-tcp/client", {"id": "sim-1"})
                    self.assertEqual(failure.exception.code, 400)
                    status, _ = api("/api/local-tcp/stop", {})
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        if snapshot["run"]["status"] == "stopped":
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "stopped", "\n".join(snapshot["logs"][-20:]))
                finally:
                    manager.close()
                    server.shutdown()
                    thread.join()

    def test_remote_client_joins_a_server_with_a_local_client(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(
                app, Path(directory), "unused", "unused",
                tcp_defaults={"port": port},
            )
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                address = f"http://127.0.0.1:{server.server_port}"

                def api(path, payload=None):
                    data = json.dumps(payload).encode() if payload is not None else None
                    with urlopen(Request(address + path, data=data, headers={"Content-Type": "application/json"}),
                                 timeout=5) as response:
                        return response.status, json.load(response)

                try:
                    _, defaults = api("/api/local-tcp/options")
                    self.assertNotIn("mode", defaults)
                    self.assertEqual(defaults["server"]["model"], "stories-llama")
                    self.assertEqual(defaults["server"]["port"], port)
                    status, _ = api("/api/local-tcp/run", {
                        "server": {"model": "fixture", "method": "fedit", "port": port, "ticks": 1},
                        "clients": [{"id": "local-one", "rank": 4, "steps": 1}],
                    })
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        events = snapshot["events"]
                        if any(row["event"] == "listening" for row in events) and any(
                                row["event"] == "client-upload" and row["device"] == "local-one" for row in events):
                            break
                        sleep(0.05)
                    self.assertTrue(any(row["event"] == "listening" for row in snapshot["events"]),
                                    "\n".join(snapshot["logs"][-20:]))
                    self.assertNotEqual(snapshot["run"]["status"], "failed", snapshot["run"].get("error"))

                    environment = os.environ | {"PYTHONPATH": str(app)}
                    result = subprocess.run(
                        [
                            sys.executable, "-m", "fedlora.distributed.client",
                            "--host", "127.0.0.1", "--port", str(port),
                            "--id", "remote-one", "--rank", "8", "--steps", "1",
                            "--leave-after", "1", "--reconnect-timeout", "10",
                        ],
                        cwd=app.parent, env=environment, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        events = snapshot["events"]
                        if any(row["event"] == "client-upload" and row["device"] == "remote-one"
                               for row in events) and any(
                                row["event"] == "client-upload" and row["device"] == "local-one" for row in events):
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "running", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    self.assertTrue(any(row["event"] == "client-upload" and row["device"] == "remote-one"
                                        for row in events))
                    self.assertTrue(any(row["event"] == "client-upload" and row["device"] == "local-one"
                                        for row in events))
                    self.assertNotIn("mode", snapshot["run"]["settings"])

                    status, _ = api("/api/local-tcp/stop", {})
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        if snapshot["run"]["status"] == "stopped":
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "stopped", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    self.assertEqual(events[-1]["event"], "final")
                    self.assertGreaterEqual(events[-1]["version"], 1)
                finally:
                    manager.close()
                    server.shutdown()
                    thread.join()
