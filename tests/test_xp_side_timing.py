"""Isola o comando SIDE do agente legado sem carregar Win32 nem injetar teclas."""
import ast
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self):
        self.now = 10.0
    def perf_counter(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class SideTimingTests(unittest.TestCase):
    def test_timing_preserves_order_ack_and_wait(self):
        source = (ROOT / "agente_industrial_xp.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("timing_ms", "tick_elapsed_ms", "selecionar_side_sincronizado")]
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                clock = FakeClock()
                events, output = [], []
                class Lock:
                    def __enter__(self):
                        events.append("lock")
                        clock.now += .2
                    def __exit__(self, *args):
                        events.append("unlock")
                class Connection:
                    def sendall(self, value):
                        events.append(value)
                        clock.now += .002
                def key(name):
                    events.append(name)
                    clock.now += .05
                    return True
                def emit(value):
                    events.append("log")
                    output.append(value)
                ns = {
                    "time": clock, "json": json, "print": emit,
                    "_get_tick_count": lambda: int(round(clock.now * 1000)) & 0xffffffff,
                    "XP_TIMING_ENABLED": enabled,
                    "_capture_command_lock": Lock(),
                    "_side_timing_count": 0,
                    "_side_phase_trial": None,
                    "_last_capture_timing": {"ended_at": 10.2,
                                             "metrics": {"capture_lock_held_ms": 250.}},
                    "SIDE_PREVIEW_SETTLE_SECONDS": .35,
                    "SIDE_SYNC_ACK": b"ACK_SIDE_KEYUP",
                    "apertar_tecla_fisica": key,
                }
                exec(compile(ast.Module(body=nodes, type_ignores=[]), "xp-agent", "exec"), ns)
                ns["selecionar_side_sincronizado"](Connection())
                self.assertEqual(events[:4], ["lock", "DOWN", b"ACK_SIDE_KEYUP", "unlock"])
                self.assertAlmostEqual(clock.now - 10., .602)
                if enabled:
                    self.assertEqual(events[-1], "log")
                    report = json.loads(output[0].split(" ", 1)[1])
                    self.assertEqual(report["lock_wait_ms"], 200.)
                    self.assertEqual(report["keydown_keyup_ms"], 50.)
                    self.assertEqual(report["settle_ms"], 350.)
                    self.assertEqual(report["tick_ms"]["settle"], 350)
                    self.assertEqual(report["tick_ms"]["command_to_ack"], 602)
                    self.assertEqual(report["configured_settle_ms"], 350.)
                    self.assertEqual(report["ack_send_ms"], 2.)
                    self.assertEqual(report["command_to_ack_ms"], 602.)
                    self.assertEqual(report["last_capture_end_relative_to_command_ms"], 200.)
                else:
                    self.assertEqual(output, [])
                    self.assertEqual(len(events), 4)

    def test_no_ack_on_failed_key(self):
        tree = ast.parse((ROOT / "agente_industrial_xp.py").read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("timing_ms", "tick_elapsed_ms", "selecionar_side_sincronizado")]
        import threading
        from unittest.mock import Mock
        conn = Mock()
        ns = {"time": FakeClock(), "XP_TIMING_ENABLED": True,
              "_get_tick_count": lambda: 10000,
              "_capture_command_lock": threading.RLock(), "_last_capture_timing": None,
              "_side_phase_trial": None,
              "apertar_tecla_fisica": lambda name: False}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "xp-agent", "exec"), ns)
        ns["selecionar_side_sincronizado"](conn)
        conn.sendall.assert_not_called()
