import contextlib
import io
import tempfile
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.request import urlopen

from fedlora.dashboard import RunManager, handler_for, prepared_dataset_dir, prepared_validation_file
from fedlora.server import main


class ServerEntryPointTests(unittest.TestCase):
    def test_one_port_command_prefills_dynamic_tcp_server(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory, \
                patch("fedlora.server.serve_dashboard") as serve, \
                patch("fedlora.server._optional_command", return_value=None), \
                patch("fedlora.dashboard.prepared_llama_paths", return_value={}), \
                patch("fedlora.dashboard.prepared_validation_file", return_value=""), \
                patch("fedlora.dashboard.prepared_dataset_dir", return_value=""), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            main([
                "--port", "5123", "--dashboard-port", "8766",
                "--app-dir", str(app), "--output", directory,
            ])
            manager = serve.call_args.args[0]
            self.assertEqual(manager.tcp_defaults, {"port": 5123})
            self.assertEqual(serve.call_args.args[1], 8766)
            self.assertEqual(manager.demo, "tinystories")
            self.assertIn("#local-tcp", output.getvalue())
            self.assertIsNone(manager.flwr)
            self.assertIsNone(manager.superlink)

    def test_massive_demo_flag_selects_the_massive_view(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory, \
                patch("fedlora.server.serve_dashboard") as serve, \
                patch("fedlora.server._optional_command", return_value=None), \
                patch("fedlora.dashboard.prepared_llama_paths", return_value={}), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            main([
                "--port", "5123", "--demo", "massive",
                "--app-dir", str(app), "--output", directory,
            ])
            self.assertEqual(serve.call_args.args[0].demo, "massive")
            self.assertIn("#massive", output.getvalue())

    def test_detects_a_prepared_validation_default(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(prepared_validation_file(root), "")
            validation = root / "outputs" / "demo" / "shards" / "validation.jsonl"
            validation.parent.mkdir(parents=True)
            validation.write_text("{}\n", encoding="utf-8")
            self.assertEqual(prepared_validation_file(root), "outputs/demo/shards/validation.jsonl")
            with patch("fedlora.dashboard.prepared_llama_paths", return_value={}), \
                    patch("fedlora.dashboard.prepared_validation_file", return_value="outputs/demo/shards/validation.jsonl"), \
                    patch("fedlora.dashboard.prepared_dataset_dir", return_value=""):
                manager = RunManager(app, root / "runs", None, None)
            self.assertEqual(manager.tcp_defaults["validation-file"], "outputs/demo/shards/validation.jsonl")

    def test_detects_a_prepared_dataset_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(prepared_dataset_dir(root), "")
            validation = root / "outputs" / "demo" / "shards" / "validation.jsonl"
            shard = validation.parent / "client-001.jsonl"
            validation.parent.mkdir(parents=True)
            validation.write_text("{}\n", encoding="utf-8")
            shard.write_text("{}\n", encoding="utf-8")
            self.assertEqual(prepared_dataset_dir(root, "outputs/demo/shards/validation.jsonl"), "outputs/demo/shards")
            self.assertEqual(prepared_dataset_dir(root), "outputs/demo/shards")

    def test_initial_view_script_is_injected_for_the_selected_demo(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(app, Path(directory), None, None, demo="massive")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                service = Thread(target=server.serve_forever)
                service.start()
                try:
                    with urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=5) as response:
                        page = response.read()
                    self.assertIn(b'location.hash = "#massive"', page)
                finally:
                    manager.close()
                    server.shutdown()
                    service.join()

    def test_flower_start_reports_a_missing_runtime(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(app, Path(directory), None, None)
            with self.assertRaisesRegex(RuntimeError, "Flower runtime not found"):
                manager.start({})


if __name__ == "__main__":
    unittest.main()
