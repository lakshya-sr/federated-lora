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

    def test_validates_remote_mode_and_option_defaults(self):
        root = Path.cwd()
        config = validate({
            "mode": "remote",
            "server": {"model": "fixture", "port": 5123, "client-count": 2},
            "clients": [],
        }, root)
        self.assertEqual(config["mode"], "remote")
        self.assertEqual(config["clients"], [])
        self.assertEqual(config["server"]["client-count"], 2)
        with self.assertRaisesRegex(ValueError, "fixed TCP port"):
            validate({"mode": "remote", "server": {"port": 0}, "clients": []}, root)
        with self.assertRaisesRegex(ValueError, "no local client roster"):
            validate({"mode": "remote", "server": {"port": 5123}, "clients": [{}]}, root)
        with self.assertRaisesRegex(ValueError, "Client count"):
            validate({"mode": "remote", "server": {"port": 5123, "client-count": 0}, "clients": []}, root)
        with self.assertRaisesRegex(ValueError, "Choose local or remote"):
            validate({"mode": "other", "server": {}, "clients": []}, root)

        from fedlora.distributed.local_console import options
        self.assertEqual(options()["server"]["model"], "stories-llama")
        configured = options({"mode": "remote", "port": 5123})
        self.assertEqual(configured["mode"], "remote")
        self.assertEqual(configured["server"]["port"], 5123)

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
                        self.assertIn(b'id="tcp-mode"', page)
                        self.assertIn(b'name="client-count"', page)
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
                        if snapshot["run"]["status"] in ("completed", "failed"):
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "completed", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    registered = {row["device"]: (row["rank"], row["steps"])
                                  for row in events if row["event"] == "registered"}
                    self.assertEqual(registered, {row["id"]: (row["rank"], row["steps"]) for row in clients})
                    self.assertEqual({row["device"] for row in events if row["event"] == "client-upload"}, registered.keys())
                    self.assertEqual(events[-1]["version"], 1)
                    self.assertEqual(api("/api/local-tcp/config")[1], snapshot["run"]["settings"])
                finally:
                    manager.close()
                    server.shutdown()
                    thread.join()

    def test_remote_mode_accepts_a_device_that_registers_over_the_network(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(
                app, Path(directory), "unused", "unused",
                tcp_defaults={"mode": "remote", "port": port},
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
                    self.assertEqual(defaults["mode"], "remote")
                    self.assertEqual(defaults["server"]["model"], "stories-llama")
                    self.assertEqual(defaults["server"]["port"], port)
                    status, _ = api("/api/local-tcp/run", {
                        "mode": "remote",
                        "server": {"model": "fixture", "method": "fedit", "port": port, "ticks": 1, "client-count": 1},
                        "clients": [],
                    })
                    self.assertEqual(status, 202)
                    deadline = monotonic() + 25
                    listening = False
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        listening = any(row["event"] == "listening" for row in snapshot["events"])
                        if listening and snapshot["run"]["status"] in ("running", "failed"):
                            break
                        sleep(0.05)
                    self.assertTrue(listening, "\n".join(snapshot["logs"][-20:]))
                    self.assertNotEqual(snapshot["run"]["status"], "failed", snapshot["run"].get("error"))

                    environment = os.environ | {"PYTHONPATH": str(app)}
                    result = subprocess.run(
                        [
                            sys.executable, "-m", "fedlora.distributed.client",
                            "--host", "127.0.0.1", "--port", str(port),
                            "--id", "remote-client", "--rank", "8", "--steps", "1",
                            "--reconnect-timeout", "10",
                        ],
                        cwd=app.parent, env=environment, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

                    deadline = monotonic() + 35
                    while monotonic() < deadline:
                        _, snapshot = api("/api/local-tcp/run")
                        if snapshot["run"]["status"] in ("completed", "failed"):
                            break
                        sleep(0.05)
                    self.assertEqual(snapshot["run"]["status"], "completed", "\n".join(snapshot["logs"][-20:]))
                    events = snapshot["events"]
                    self.assertTrue(any(row["event"] == "registered" and row["device"] == "remote-client"
                                        for row in events))
                    self.assertTrue(any(row["event"] == "client-upload" and row["device"] == "remote-client"
                                        for row in events))
                    self.assertEqual(snapshot["run"]["settings"]["mode"], "remote")
                    self.assertEqual(events[-1]["event"], "final")
                    self.assertEqual(events[-1]["version"], 1)
                finally:
                    manager.close()
                    server.shutdown()
                    thread.join()
