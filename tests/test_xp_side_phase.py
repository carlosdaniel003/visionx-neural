"""Valida gate e relogio XP sem importar Win32 nem enviar teclas."""
import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_phase(**extra):
    tree = ast.parse((ROOT / "agente_industrial_xp.py").read_text(encoding="utf-8"))
    names = {"SidePhaseTrial", "tick_elapsed_ms", "capture_slot"}
    nodes = [n for n in tree.body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    ns = dict(contextmanager=contextmanager, json=json, os=os, **extra)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "xp-agent", "exec"), ns)
    return ns


class SidePhaseTests(unittest.TestCase):
    def test_hold_after_ack_and_rollover(self):
        phase = load_phase()["SidePhaseTrial"]("unused.json")
        phase.arm(0xfffffff0, True)
        self.assertEqual(phase.remaining_ms(0x10, True), 343)
        self.assertEqual(phase.remaining_ms(0x167, True), 0)
        phase.record_sent(0x167, True)
        self.assertEqual(phase.samples[0]["ack_to_capture_start_tick_ms"], 375)
        self.assertEqual(phase.remaining_ms(0x168, True), 0)

    def test_new_ack_replaces_old_and_lease_expiry_clears(self):
        phase = load_phase()["SidePhaseTrial"]("unused.json")
        phase.arm(1000, True)
        phase.arm(1200, True)
        self.assertEqual(phase.remaining_ms(1375, True), 200)
        self.assertEqual(phase.remaining_ms(1375, False), 0)
        self.assertEqual(phase.remaining_ms(1375, True), 0)
        phase.arm(2000, False)
        self.assertEqual(phase.remaining_ms(2000, True), 0)

    def test_sleep_releases_lock_and_rechecks_new_ack(self):
        state = {"tick": 1000, "locked": False, "sleeps": []}
        class Lock:
            def __enter__(self):
                self_outer.assertFalse(state["locked"])
                state["locked"] = True
            def __exit__(self, *args):
                state["locked"] = False
        self_outer = self
        class Clock:
            def sleep(self, seconds):
                self_outer.assertFalse(state["locked"])
                state["sleeps"].append(seconds)
                state["tick"] += round(seconds * 1000)
                if len(state["sleeps"]) == 1:
                    phase.arm(state["tick"], True)
        ns = load_phase(_capture_command_lock=Lock(), time=Clock(),
                        _get_tick_count=lambda: state["tick"],
                        pausa_pos_envio=lambda: .18, SHADOW_CAPTURE_PAUSE_SECONDS=.18)
        phase = ns["SidePhaseTrial"]("unused.json")
        ns["_side_phase_trial"] = phase
        phase.arm(1000, True)
        with ns["capture_slot"]():
            self.assertTrue(state["locked"])
            self.assertEqual(state["tick"], 1750)
        self.assertFalse(state["locked"])
        self.assertEqual(state["sleeps"], [.375, .375])

    def test_failure_and_age_return_legacy(self):
        phase = load_phase()["SidePhaseTrial"]("unused.json")
        phase.arm(10, True)
        self.assertEqual(phase.remaining_ms(10011, True), 0)
        phase.arm(20000, True)
        phase.record_sent(20001, True)
        self.assertIsNotNone(phase.failure)
        phase.arm(21000, True)
        self.assertEqual(phase.remaining_ms(21000, True), 0)

    def test_report_records_first_success_only_and_is_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phase.json"
            phase = load_phase()["SidePhaseTrial"](str(path))
            phase.flush()
            self.assertEqual(json.loads(path.read_text())["sample_count"], 0)
            for i in range(25):
                phase.arm(i * 1000, True)
                phase.record_sent(i * 1000 + 390, True)
                phase.record_sent(i * 1000 + 800, True)
            phase.flush()
            report = json.loads(path.read_text())
            self.assertEqual(report["sample_count"], 20)
            self.assertTrue(report["enabled"])
            self.assertEqual(report["hold_after_ack_ms"], 375)
            phase.fail("TCP")
            phase.flush()
            self.assertFalse(json.loads(path.read_text())["enabled"])
