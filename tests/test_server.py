import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fedlora.dashboard import RunManager
from fedlora.server import main


class ServerEntryPointTests(unittest.TestCase):
    def test_one_port_command_prefills_remote_tcp_mode(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory, \
                patch("fedlora.server.serve_dashboard") as serve, \
                patch("fedlora.server._optional_command", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            main([
                "--port", "5123", "--dashboard-port", "8766",
                "--app-dir", str(app), "--output", directory,
            ])
            manager = serve.call_args.args[0]
            self.assertEqual(manager.tcp_defaults, {"mode": "remote", "port": 5123})
            self.assertEqual(serve.call_args.args[1], 8766)
            self.assertIsNone(manager.flwr)
            self.assertIsNone(manager.superlink)

    def test_flower_start_reports_a_missing_runtime(self):
        app = Path(__file__).resolve().parents[1] / "scripts"
        with tempfile.TemporaryDirectory() as directory:
            manager = RunManager(app, Path(directory), None, None)
            with self.assertRaisesRegex(RuntimeError, "Flower runtime not found"):
                manager.start({})


if __name__ == "__main__":
    unittest.main()
