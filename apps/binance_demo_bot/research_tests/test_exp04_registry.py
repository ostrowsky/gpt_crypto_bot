import json
import tempfile
import unittest
from pathlib import Path
import exp04_registry as m


class Registry(unittest.TestCase):
    def test_history(self):
        x = dict(rule="E4", stage="accepted_offline", ts="1")
        y = dict(x, stage="not_shown")
        rows = m.merge([("trader", "a:1", x), ("trader", "b:2", dict(reversed(list(x.items())))),
                        ("signal", "c:1", x), ("trader", "a:2", y)])
        self.assertEqual(len(rows), 3)
        self.assertIn(["a:1", "b:2"], [r["sources"] for r in rows])
        self.assertEqual({r["stage"] for r in rows}, {"accepted_offline", "not_shown"})

    def test_missing(self):
        with self.assertRaises(ValueError):
            m.merge([("trader", "a", dict(rule="A"))])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                m.fingerprint(Path(folder)/"absent")

    def test_invalid(self):
        self.assertEqual(m.flag("X.invalid_lookahead_1seed.json"), "QUARANTINE")
        self.assertEqual(m.flag("X.run1_later_bar.json"), "QUARANTINE")
        self.assertEqual(m.flag("X_TEST.json"), "INDEX_ONLY")

    def test_control(self):
        self.assertRaises(ValueError, m.checks, {}, {}, {})
        result = m.checks({"robust": False}, {"paired_vs_fc": {"mean_pct": .01}},
                          {"paired_vs_fc": {"mean_pct": .001}, "decision": {"gain_shown": False}})
        self.assertIs(result["fc_robust"], False)
        self.assertIs(result["g3a_gain"], False)
