import json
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
        config = validate({"server": {"method": "fedit"}, "clients": [{"rank": 4}, {"rank": 16}]}, root)
        self.assertEqual([client["rank"] for client in config["clients"]], [8, 8])
        for payload, message in (
            ({"clients": [{"id": "same"}, {"id": "same"}]}, "appears more than once"),
            ({"clients": [{"steps": False}]}, "Steps"),
            ({"server": {"model": "fixture"}, "clients": [{"precision": "nf4"}]}, "fp32"),
            ({"server": {"model": "tinystories", "validation-file": "missing.jsonl"}}, "existing file"),
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, message):
                validate(payload, root)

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
                        self.assertIn(b'href="#local-tcp"', response.read())
                    with self.assertRaises(HTTPError) as failure:
                        api("/api/local-tcp/run", {"clients": []})
                    self.assertEqual(failure.exception.code, 400)

                    clients = [{"id": f"worker-{rank}", "rank": rank, "steps": steps}
                               for rank, steps in ((2, 1), (8, 3), (16, 2))]
                    status, _ = api("/api/local-tcp/run", {"server": {"ticks": 1}, "clients": clients})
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
