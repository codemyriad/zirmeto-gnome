# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the apps' offline patch format without a checkout or Apple SDK."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools import export_apple


class AppleExport(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.repo = Path(work.name)
        self.directory = self.repo / "Cohere"
        self.directory.mkdir()
        self.manifest = self.directory / "pins.json"
        self.alignment = {"name": "transcribe-auto-cjk.patch", "sha256": "app-owned"}

    def export(self, **fields):
        pins = {"patches": [self.alignment], **fields}
        self.manifest.write_text(json.dumps(pins))
        export_apple.export(self.repo, check=False)
        # Repeated exports must preserve pin order and avoid duplicate entries.
        first = self.manifest.read_bytes()
        export_apple.export(self.repo, check=False)
        self.assertEqual(self.manifest.read_bytes(), first)
        export_apple.export(self.repo, check=True)
        entries = json.loads(first)["patches"]
        self.assertEqual(entries[0], self.alignment)
        names = [entry["name"] for entry in entries]
        self.assertEqual(len(names), len(set(names)))
        for entry in entries[1:]:
            data = (self.directory / entry["name"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
            if "engineRevision" in fields:
                self.assertEqual(len(data), entry["bytes"])
            else:
                self.assertNotIn("bytes", entry)
        return names

    def mac(self, *architectures):
        return self.export(
            source={"commit": export_apple.UPSTREAM}, architectures=architectures
        )

    def test_opt_in_and_drift(self):
        names = self.mac("arm64", "x86_64", "x86_64h")
        self.assertEqual(names[-1], "transcribe-x86_64.patch")
        intel = self.directory / names[-1]
        data = intel.read_text()
        for source in export_apple.INTEL_SOURCES:
            self.assertIn("b/zirmeto-inference/" + source, data)
        intel.write_text("stale")
        with self.assertRaisesRegex(SystemExit, "Out of date"):
            export_apple.export(self.repo, check=True)
        self.assertEqual(intel.read_text(), "stale")

    def test_unmodified_mac(self):
        self.assertNotIn("transcribe-x86_64.patch", self.mac("arm64", "x86_64"))

    def test_ios_simulator(self):
        names = self.export(
            engineRevision=export_apple.UPSTREAM, architectures=["arm64", "x86_64"]
        )
        self.assertNotIn("transcribe-x86_64.patch", names)

    def test_requires_generic_fallback(self):
        with self.assertRaisesRegex(ValueError, "fallback"):
            self.mac("arm64", "x86_64h")

    def test_stale_intel_pin(self):
        self.mac("arm64", "x86_64", "x86_64h")
        pins = json.loads(self.manifest.read_bytes())
        pins["architectures"].remove("x86_64h")
        self.manifest.write_text(json.dumps(pins))
        with self.assertRaisesRegex(ValueError, "pinned Intel"):
            export_apple.export(self.repo, check=True)
