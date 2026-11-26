"""Testes de BMP e gate, sem Win32, rede ou comandos de teclado."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from xp_capture_bmp import (make_bmp, bitmap_payload, BmpCaptureStrategy,
                            UnsafeBitmapState, AUDIT_GAP_MS)


class BmpTests(unittest.TestCase):
    def test_bottom_up_32bit_header_and_pixels(self):
        raw = make_bmp(3, 2, bytes(range(24)))
        self.assertEqual(len(raw), 78)
        self.assertEqual(struct.unpack_from("<iiHHI", raw, 18), (3, 2, 1, 32, 0))
        self.assertEqual(bytes(bitmap_payload(raw, 3, 2)), bytes(range(24)))
        with self.assertRaises(ValueError):
            bitmap_payload(raw, 2, 3)
        with self.assertRaises(ValueError):
            bitmap_payload(raw[:-1], 3, 2)

    def make_strategy(self, mode, folder):
        self.now = 1000
        return BmpCaptureStrategy(mode, 3, 2, lambda: self.now, None,
                                  str(Path(folder) / "report.json"))

    def sample(self, strategy, legacy, candidate):
        self.now += AUDIT_GAP_MS
        return strategy.choose(lambda: legacy, lambda: candidate)

    def test_audit_never_transmits_candidate_and_writes_once(self):
        legacy = make_bmp(3, 2, bytes(range(24)))
        candidate = bytearray(legacy)
        candidate[6] = 1  # cabecalho reservado; pixels iguais, bytes diferentes
        candidate = bytes(candidate)
        with tempfile.TemporaryDirectory() as folder:
            s = self.make_strategy("audit", folder)
            for _ in range(10):
                self.assertEqual(self.sample(s, legacy, candidate), (legacy, "disk_audit"))
            self.assertTrue(s.verified)
            self.assertEqual(self.sample(s, legacy, candidate), (legacy, "disk_audited"))
            s.flush_report()
            report = json.loads(Path(s.report_path).read_text())
            self.assertTrue(report["verified"])
            self.assertEqual(len(report["samples"]), 10)
            self.assertEqual(report["ram_frames_at_report"], 0)

    def test_ram_requires_ten_pairs_and_falls_back_on_failure(self):
        legacy = make_bmp(3, 2, bytes(range(24)))
        with tempfile.TemporaryDirectory() as folder:
            s = self.make_strategy("ram", folder)
            for _ in range(10):
                self.assertEqual(self.sample(s, legacy, legacy)[1], "disk_audit")
            self.assertEqual(self.sample(s, legacy, legacy)[1], "ram")
            def broken():
                raise ValueError("GDI")
            self.assertEqual(s.choose(lambda: legacy, broken), (legacy, "disk_fallback"))
            self.assertEqual(s.choose(lambda: legacy, broken), (legacy, "disk_fallback"))
            self.assertFalse(s.verified)

    def test_mismatch_latches_disk_and_limits_frequency(self):
        legacy = make_bmp(3, 2, bytes(range(24)))
        changed = make_bmp(3, 2, b"\xff" * 24)
        with tempfile.TemporaryDirectory() as folder:
            s = self.make_strategy("ram", folder)
            self.assertEqual(self.sample(s, legacy, legacy)[1], "disk_audit")
            self.assertEqual(s.choose(lambda: legacy, lambda: changed)[1], "disk")
            self.assertEqual(self.sample(s, legacy, changed)[0], legacy)
            self.assertIsNotNone(s.failure)
            self.assertEqual(self.sample(s, legacy, legacy)[1], "disk_fallback")

    def test_unsafe_selection_drops_current_frame(self):
        legacy = make_bmp(3, 2, bytes(range(24)))
        with tempfile.TemporaryDirectory() as folder:
            s = self.make_strategy("audit", folder)
            def broken():
                raise UnsafeBitmapState("restore")
            with self.assertRaises(UnsafeBitmapState):
                s.choose(lambda: legacy, broken)
            self.assertEqual(s.choose(lambda: legacy, broken), (legacy, "disk_fallback"))
