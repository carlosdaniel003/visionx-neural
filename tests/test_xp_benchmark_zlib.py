"""Benchmark offline: sem Win32 GUI, teclas ou rede."""
import ast
from pathlib import Path
import unittest
from xp_benchmark_zlib import benchmark, tick_elapsed, make_tick_clock


class BenchmarkTests(unittest.TestCase):
    def test_roundtrip_each_level(self):
        raw = bytes(range(256)) * 4096
        _, tick = make_tick_clock()
        results = benchmark(raw, 3, tick)
        self.assertEqual([r["level"] for r in results], [1, 3, 6])
        for row in results:
            self.assertEqual(row["exact_roundtrips"], 3)
            self.assertTrue(row["within_receiver_limit"])
            self.assertEqual(len(row["samples"]), 3)

    def test_rollover(self):
        self.assertEqual(tick_elapsed(0xfffffffe, 3), 5)

    def test_default_level_and_invalid_config(self):
        source = (Path(__file__).resolve().parents[1] / "agente_industrial_xp.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compression_level"]
        ns = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "xp-agent", "exec"), ns)
        level = ns["compression_level"]
        for value in (None, "", "0", "9", "bad"):
            self.assertEqual(level(value), 6)
        for value in ("1", "3", "6"):
            self.assertEqual(level(value), int(value))



class LiveBenchmarkTests(unittest.TestCase):
    def test_live_paces_every_sample_without_warmup(self):
        from unittest.mock import patch
        import xp_benchmark_zlib as module
        raw = bytes(range(256)) * 64
        _, tick = make_tick_clock()
        with patch.object(module.time, "sleep") as sleep, patch.object(
                module.zlib, "compress", wraps=module.zlib.compress) as compress:
            results = module.benchmark(raw, 3, tick, gap_seconds=3., warmup=False)
        self.assertEqual(compress.call_count, 9)
        self.assertEqual(sleep.call_count, 9)
        self.assertTrue(all(call.args == (3.,) for call in sleep.call_args_list))
        self.assertEqual(sum(x["exact_roundtrips"] for x in results), 9)

    def test_live_snapshot_only_reads_matching_complete_bmp(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import struct
        import xp_benchmark_zlib as module
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.bmp"
            raw = bytearray(58)
            raw[:2] = b"BM"
            struct.pack_into("<I", raw, 2, len(raw))
            struct.pack_into("<I", raw, 10, 54)
            path.write_bytes(raw)
            with patch.object(module.time, "sleep"):
                self.assertEqual(module.load_live_snapshot(str(path)), bytes(raw))
            self.assertEqual(path.read_bytes(), bytes(raw))
            raw[2:6] = b"\x00" * 4
            path.write_bytes(raw)
            with patch.object(module.time, "sleep"), self.assertRaises(RuntimeError):
                module.load_live_snapshot(str(path))

    def test_live_priority_failure_aborts_before_clock_or_bmp(self):
        from unittest.mock import patch
        import xp_benchmark_zlib as module
        with patch("sys.argv", ["xp_benchmark_zlib.py", "--live"]), patch.object(
                module, "enable_idle_priority", side_effect=RuntimeError("priority")):
            with patch.object(module, "clock_check") as clock, patch.object(
                    module, "load_live_snapshot") as snapshot:
                with self.assertRaises(RuntimeError):
                    module.main()
                clock.assert_not_called()
                snapshot.assert_not_called()
