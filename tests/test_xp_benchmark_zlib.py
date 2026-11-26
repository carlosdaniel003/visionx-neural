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
