import hashlib
import os
import subprocess
import wave
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import select_backend as selector


class Selection(unittest.TestCase):
    def test_workloads_and_fallback(self):
        rows = [{"openMs": 100}] + [
            {"wallMs": ms, "words": 1, "backend": "vulkan", "fallback": 0}
            for ms in (50, 10, 10, 100, 10, 10)]
        self.assertEqual(selector.cost(rows, "vulkan", False), 150)
        self.assertEqual(selector.cost(rows, "vulkan", True), 240)
        rows[-1]["backend"] = "cpu"
        with self.assertRaises(ValueError):
            selector.cost(rows, "vulkan", True)

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(selector.subprocess, "check_output", return_value="GPU driver 1")
    def test_cache(self, probe):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lib").mkdir()
            module = root / "lib/libggml-vulkan.so"
            args = SimpleNamespace(cpu=True, build=root, cache=root / "cache",
                                   model=root / "model", sample=root / "absent",
                                   threads=4, workload="phrase", style="clean")
            for path in [args.model, module, root / "zi-benchmark", root / "zi-parity"]:
                path.touch()
            self.assertEqual(selector.select(args), "cpu")
            probe.assert_not_called()
            args.cpu = False
            inventory = {"vulkan": selector.probe("vulkan")}
            original = selector.key(args, inventory)
            args.cache.write_text(selector.json.dumps({"key": original, "backend": "vulkan"}))
            self.assertEqual(selector.select(args), "vulkan")
            for path in [args.model, module]:
                path.write_bytes(b"changed")
                self.assertNotEqual(selector.key(args, inventory), original)
                path.write_bytes(b"")
            args.workload = "recording"
            self.assertNotEqual(selector.key(args, inventory), original)
            args.workload = "phrase"
            probe.return_value = "GPU driver 2"
            with self.assertRaises(FileNotFoundError):
                selector.select(args)  # stale cache requires a fresh public fixture

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(selector, "trial")
    @patch.object(selector.subprocess, "check_output")
    def test_partial_inventory(self, probe, trial):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lib").mkdir()
            args = SimpleNamespace(cpu=False, build=root, cache=root / "cache",
                                   model=root / "model", sample=root / "sample.wav",
                                   threads=4, workload="phrase", style="clean")
            for name in selector.MODULE.values():
                (root / "lib" / f"libggml-{name}.so").touch()
            for path in [args.model, root / "zi-benchmark", root / "zi-parity"]:
                path.touch()
            with wave.open(str(args.sample), "wb") as sample:
                sample.setparams((1, 2, 16000, 0, "NONE", ""))
                sample.writeframes(bytes(32))
            digest = hashlib.sha256(args.sample.read_bytes()).hexdigest()
            with patch.object(selector, "JFK", digest):
                probe.side_effect = ["vk", FileNotFoundError(), "hip",
                                     subprocess.CalledProcessError(1, "modinfo")]
                trial.side_effect = [10, 5]
                self.assertEqual(selector.select(args), "vulkan")
                self.assertEqual([c.args[1] for c in trial.call_args_list], ["cpu", "vulkan"])

                trial.reset_mock()
                probe.side_effect = ["vk", " ", "hip", ""]
                self.assertEqual(selector.select(args), "vulkan")
                trial.assert_not_called()

                probe.side_effect = ["vk", "cuda", "hip", "driver"]
                trial.side_effect = [10, 5, 3, 1]
                self.assertEqual(selector.select(args), "rocm")

                trial.reset_mock()
                probe.side_effect = ["", "", subprocess.TimeoutExpired("rocminfo", 15)]
                self.assertEqual(selector.select(args), "cpu")
                trial.assert_not_called()
