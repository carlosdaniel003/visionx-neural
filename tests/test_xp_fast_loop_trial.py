"""Teste do pacing legado sem importar Win32, rede ou injetar teclas."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_trial():
    source = (ROOT / "agente_industrial_xp.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "FastLoopTrial"]
    namespace = {"json": json, "os": os}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "xp-agent", "exec"), namespace)
    return namespace["FastLoopTrial"]


class FastLoopTrialTests(unittest.TestCase):
    def test_opt_in_only_after_success_with_lease(self):
        trial_class = load_trial()
        for value in (None, "", "0", "25", "100", "150", "invalid"):
            trial = trial_class(value, "unused.json")
            self.assertEqual(trial.delay_ms(True, True), 100)
            self.assertFalse(trial.dirty)
        trial = trial_class("50", "unused.json")
        self.assertEqual(trial.delay_ms(True, True), 50)
        self.assertEqual(trial.delay_ms(False, True), 100)
        self.assertEqual(trial.delay_ms(True, False), 100)
        self.assertEqual(trial.delay_ms(False, False), 100)

    def test_failure_latches_default_without_reactivation(self):
        trial = load_trial()("50", "unused.json")
        trial.fail("TCP")
        self.assertEqual(trial.delay_ms(True, True), 100)
        self.assertFalse(trial.should_sample(trial.delay_ms(True, True)))
        trial.fail("later")
        self.assertEqual(trial.failure, "TCP")

    def test_report_bounded_and_updated_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pacing.json"
            trial = load_trial()("50", str(path))
            trial.flush()
            self.assertEqual(json.loads(path.read_text())["sample_count"], 0)
            for i in range(30):
                trial.record(187, 47)
            trial.flush()
            report = json.loads(path.read_text())
            self.assertEqual(report["sample_count"], 20)
            self.assertEqual(report["effective_fast_loop_ms"], 50)
            self.assertEqual(report["post_send_fast_ms"], 180)
            self.assertEqual(report["side_settle_ms"], 350)
            self.assertFalse(trial.should_sample(50))
            trial.fail("capture")
            trial.flush()
            self.assertEqual(json.loads(path.read_text())["effective_fast_loop_ms"], 100)

    def test_report_failure_disables_experiment(self):
        with tempfile.TemporaryDirectory() as folder:
            trial = load_trial()("50", str(Path(folder) / "missing" / "pacing.json"))
            trial.flush()
            self.assertIsNotNone(trial.failure)
            self.assertEqual(trial.delay_ms(True, True), 100)
            self.assertFalse(trial.dirty)

    def test_agent_preserves_original_main_waits(self):
        source = (ROOT / "agente_industrial_xp.py").read_text(encoding="utf-8")
        self.assertIn("SHADOW_CAPTURE_PAUSE_SECONDS = 0.18", source)
        self.assertIn("DEFAULT_CAPTURE_PAUSE_SECONDS = 3.0", source)
        self.assertIn("SIDE_PREVIEW_SETTLE_SECONDS = 0.35", source)
        self.assertIn("SHADOW_LEASE_SECONDS = 25.0", source)
        self.assertIn("aguardar_proximo_envio()", source)
