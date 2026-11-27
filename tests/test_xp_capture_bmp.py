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



class GdiSelectionTests(unittest.TestCase):
    def reader(self, selected, fail_restore=False, rows=2):
        import ctypes
        from xp_capture_bmp import GdiBmpReader
        reader = GdiBmpReader.__new__(GdiBmpReader)
        reader.handle_mask = 0xffffffff
        reader.last_diagnostic = None
        state = {"selected": selected, "calls": []}
        def current(dc, kind):
            return state["selected"]
        def select(dc, handle):
            previous = state["selected"]
            state["calls"].append(handle)
            if fail_restore and handle == 0x80000010:
                return 0
            state["selected"] = handle
            return previous
        def read(dc, bitmap, start, height, pixels, info, usage):
            self.assertEqual(bitmap, 0x80000010)
            self.assertEqual(state["selected"], 0x20)
            ctypes.memmove(pixels, bytes(range(24)), 24)
            return rows
        reader.current, reader.select, reader.read = current, select, read
        return reader, state

    def test_signed_pywin32_handle_matches_unsigned_ctypes_handle(self):
        from xp_capture_bmp import normalize_handle, valid_handle
        self.assertEqual(normalize_handle(-2147483632, 0xffffffff), 0x80000010)
        self.assertFalse(valid_handle(-1, 0xffffffff))
        self.assertFalse(valid_handle(None, 0xffffffff))
        reader, state = self.reader(0x80000010)
        raw = reader.capture(1, 2, -2147483632, 0x20, 3, 2)
        self.assertEqual(bytes(bitmap_payload(raw, 3, 2)), bytes(range(24)))
        self.assertEqual(state["calls"], [0x20, 0x80000010])
        self.assertEqual(state["selected"], 0x80000010)

    def test_save_bitmap_already_deselected(self):
        reader, state = self.reader(0x20)
        raw = reader.capture(1, 2, -2147483632, 0x20, 3, 2)
        self.assertEqual(bytes(bitmap_payload(raw, 3, 2)), bytes(range(24)))
        self.assertEqual(state["calls"], [])
        self.assertTrue(reader.last_diagnostic["already_deselected"])

    def test_unknown_selection_fails_closed(self):
        reader, state = self.reader(0x99)
        with self.assertRaises(ValueError):
            reader.capture(1, 2, -2147483632, 0x20, 3, 2)
        self.assertEqual(state["calls"], [])
        self.assertEqual(reader.last_diagnostic["selected"], "0x99")

    def test_partial_read_restores_selection(self):
        reader, state = self.reader(0x80000010, rows=1)
        with self.assertRaises(ValueError):
            reader.capture(1, 2, -2147483632, 0x20, 3, 2)
        self.assertEqual(state["selected"], 0x80000010)
        self.assertEqual(reader.last_diagnostic["rows"], 1)

    def test_restore_failure_is_unsafe(self):
        reader, state = self.reader(0x80000010, fail_restore=True)
        with self.assertRaises(UnsafeBitmapState):
            reader.capture(1, 2, -2147483632, 0x20, 3, 2)
        self.assertEqual(reader.last_diagnostic["stage"], "restore")
