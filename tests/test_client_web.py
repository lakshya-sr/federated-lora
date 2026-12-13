import json
import os
import unittest
from argparse import Namespace
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

from fedlora import fixture
from fedlora.distributed.client import run
from fedlora.distributed.client_web import ClientControl, handler_for
from fedlora.distributed.protocol import TOKEN_ENV
from fedlora.distributed.server import Mailbox, TCPServer
from fedlora.live import LiveSettings, Pending
from fedlora.simulation import Job, RunConfig


class ClientWebTests(unittest.TestCase):
    def setUp(self):
        self.config = RunConfig(outages="none")
        self.mailbox = Mailbox({"model": "fixture", "seed": self.config.seed}, self.config, LiveSettings(5), 2,
                               lambda event: None)
        tcp = self.open_server(TCPServer(("127.0.0.1", 0), self.mailbox, os.environ.get(TOKEN_ENV, "")))
        host, port = tcp.server_address
        self.control = ClientControl(Namespace(
            host=host, port=port, device_id="web-client", session_file=None, train_file=None, llama_bundle=None,
            examples=5, rank=2, steps=2, precision="fp32", delay_profile=0, seed=17, reconnect_timeout=0.5,
            poll_interval=0.01, reply_delay=3, dropout_rate=0, leave_after=None,
        ), run)
        self.http = self.open_server(ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.control)))
        self.addCleanup(self.stop_client)

    def open_server(self, server):
        self.enterContext(server)
        thread = Thread(target=server.serve_forever)
        thread.start()

        def shutdown():
            server.shutdown()
            thread.join()

        self.addCleanup(shutdown)
        return server

    def stop_client(self):
        self.control.stop()
        if self.control.thread is not None:
            self.control.thread.join(timeout=5)

    def request(self, path="/api/client", body=None, **headers):
        connection = HTTPConnection(*self.http.server_address, timeout=4)
        try:
            if body is None:
                connection.request("GET", path, headers=headers)
            else:
                connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            raw = response.read()
            if response.headers.get_content_type() == "application/json":
                raw = json.loads(raw)
            return response.status, raw
        finally:
            connection.close()

    def wait_status(self, status):
        deadline = monotonic() + 4
        while monotonic() < deadline:
            _, state = self.request()
            if state["status"] == status:
                return state
            sleep(0.02)
        self.fail(f"Expected {status}, got {state}")

    def dispatch(self):
        profile = next(iter(self.mailbox.roster(1, 1, 0).values()))
        job = Job(profile, 0, 0, fixture.initial_adapter(self.config.seed, profile.rank))
        task = Pending(profile.client_id, job, monotonic())
        key, = self.mailbox.dispatch([task])
        return {key: task}

    def test_invalid_local_path_leaves_the_previous_settings_available(self):
        with patch("pathlib.Path.expanduser", side_effect=RuntimeError("Could not determine home directory.")):
            status, state = self.request("/api/start", {"train_file": "~unknown/train.jsonl", "rank": 4})
        self.assertEqual(status, 400)
        self.assertIn("train file", state["error"])
        _, state = self.request()
        self.assertEqual(state["settings"]["train_file"], "")
        self.assertEqual(state["settings"]["rank"], 2)
        self.assertEqual(state["status"], "idle")

    def test_controls_a_fixture_job_and_shows_upload_acknowledgement(self):
        status, page = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Client control", page)
        self.assertEqual(self.request("/api/start", {"port": "wrong"})[0], 400)
        self.control.args.reply_delay = 0
        self.assertEqual(self.request("/api/start", {})[0], 202)
        self.wait_status("waiting")
        self.assertEqual(self.request("/api/start", {})[0], 409)
        pending = self.dispatch()
        deadline = monotonic() + 4
        while monotonic() < deadline:
            _, state = self.request()
            if state["uploads"] == 1:
                break
            sleep(0.02)
        self.assertEqual(state["uploads"], 1)
        arrival, = self.mailbox.collect(pending)
        self.assertIsNotNone(arrival.result)
        self.assertEqual(state["progress"]["step"], 2)
        self.mailbox.finish()
        self.wait_status("completed")

    def test_stop_leaves_the_server_without_upload_and_rejects_cross_origin_controls(self):
        self.assertEqual(self.request("/api/start", {}, Origin="https://example.invalid")[0], 403)
        self.assertEqual(self.request(Host="example.invalid")[0], 403)
        self.assertEqual(self.request()[1]["status"], "idle")
        self.assertEqual(self.request("/api/start", {"device_id": "phone"})[0], 202)
        self.wait_status("waiting")
        pending = self.dispatch()
        self.wait_status("uploading")
        self.assertEqual(self.request("/api/stop", {})[0], 202)
        state = self.wait_status("stopped")
        self.assertEqual(state["uploads"], 0)
        arrival, = self.mailbox.collect(pending)
        self.assertEqual(arrival.status, "disconnected")
