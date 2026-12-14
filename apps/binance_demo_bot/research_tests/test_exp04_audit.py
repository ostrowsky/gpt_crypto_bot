"""Offline EXP-04.1 acceptance fixtures. No exchange or user state."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import exp04_audit as a


class AuditTests(unittest.TestCase):
    def test_gap_threshold_and_terminal(self):
        for count, kind in [(11, "SHORT"), (12, "LONG")]:
            self.assertEqual(a.gaps(np.array([0, 1, count+2]), count+3), [(2, count+2, kind)])
        self.assertEqual(a.gaps(np.arange(2), 13), [(2, 13, "UNKNOWN")])
        self.assertEqual(a.gaps(np.arange(2), 14), [(2, 14, "END")])
        with self.assertRaises(ValueError):
            a.gaps(np.array([1, 1]), 5)

    def test_two_gaps_and_boundary(self):
        g = [(5, 17, "LONG"), (26, 39, "LONG"), (40, 53, "END")]
        ids, flags = a.intersections(np.array([4, 7, 17, 39]), 36, g)
        self.assertEqual(ids[0], [0, 1])
        self.assertEqual(ids[1], [0, 1, 2])
        self.assertEqual(flags[0], False)
        self.assertEqual(flags[1], True)
        self.assertEqual(ids[2], [1, 2])
        self.assertEqual(ids[3], [2])

    def test_raw_labels_and_censoring(self):
        # decision tick 3, entry 4, exit tick exclusive 7
        t = np.array([2, 4, 5, 6, 7, 8])
        p = np.ones(len(t))*10
        out = a.raw(t, p, p+1, np.array([4, 6]), np.array([7, 8]), 3)
        self.assertTrue(np.isnan(out[0]))  # missing decision-to-entry bar
        self.assertTrue(np.isnan(out[1]))  # crosses fold
        self.assertEqual(a.raw(np.arange(6), p, p+1, np.array([3]), np.array([6]), 3)[0], 1000)
        self.assertTrue(np.isnan(a.raw(t, p, p, np.array([3]), np.array([7]), 3)[0]))

    def test_damaged_input(self):
        with self.assertRaises(ValueError):
            a.verify(Path(__file__), "bogus")
        with self.assertRaises(FileNotFoundError):
            a.verify(Path(__file__+".missing"), "bogus")
        with self.assertRaises(ValueError):
            a.compare(np.array([np.nan]), np.array([0.]))
        with self.assertRaises(ValueError):
            a.compare(np.array([1.]), np.array([1.01]))

    def test_boundaries(self):
        a.embargo(100, 293)
        with self.assertRaises(ValueError):
            a.embargo(100, 292)
        with self.assertRaises(ValueError):
            a.validate_leaders(np.array([[1, -1]]), np.array([2]), 2)
        a.validate_leaders(np.array([[-1, -1], [0, 1]]), np.array([0, 2]), 2)

    def test_stats(self):
        s = a.stats(np.array([-10, -2, 4, np.nan]))
        self.assertEqual((s["n"], s["loss"], s["median"]), (3, 12, -2))
        self.assertAlmostEqual(s["share001"], 10/12)
        self.assertEqual(a.stats(np.arange(100.)**2)["trim"], np.mean(np.arange(1,99.)**2))
        self.assertIsNone(a.stats(np.array([1., 0.]))["share05"])
        self.assertIsNone(a.stats(np.array([np.nan]))["mean"])
        self.assertEqual(a.stats(-np.arange(1001.))["k001"], 2)

    def test_chains(self):
        t = np.array([0,1,2,3,4,7])
        s = np.array([1,2,1,1,1,1])
        x = np.array([-1.,-2.,-3.,1.,-4.,-6.])
        first, counts = a.chains(t,s,x,3)
        self.assertEqual(dict(zip(first, counts)), {0:3, 1:1, 5:1})
        self.assertEqual(len(a.chains(t,s,x+10,3)[0]),0)

    def test_concentration(self):
        c = a.concentration(np.array([3,4,4,3]), np.array([-2, -1, -3, 8]))
        self.assertEqual(c[0], (4,4,2))
        self.assertEqual(c[1], (3,2,1))

    def test_clock_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'elapsed.json'
            a.clock(path, 30)
            self.assertEqual(a.clock(path, 20), 50)
            with self.assertRaises(TimeoutError):
                a.clock(path, 86400-50)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'step.npz'
            a.checkpoint(p, "run", x=np.arange(3))
            self.assertTrue(a.ready(p,"run"))
            self.assertFalse(a.ready(p,"other"))
            p.write_bytes(b'damage')
            self.assertFalse(a.ready(p,"run"))


class ReportingTests(unittest.TestCase):
    def test_ledger_missing_and_multi_gap(self):
        from exp04_tables import reasons
        t = np.array([1, 10, 1000, 2000])
        reasons_list, events = reasons(t, np.array([1000,1000,1100,2500]),
                                       [(4,16,"LONG"), (30,42,"LONG")])
        self.assertEqual(reasons_list, ["LONG", "PRIOR_LONG", "CENSORED", "UNKNOWN"])
        self.assertEqual(events[0], [4,30])
        self.assertEqual(events[1], [4,30])

    def test_ledger_declares_unpriced_delay(self):
        from exp04_tables import reasons
        self.assertEqual(reasons(np.array([3]), np.array([500]), [(2,3,"SHORT")])[0],
                         ["DELAY_ONLY"])

    def test_summary_unknowns_and_first_in_chain(self):
        from exp04_tables import summarize
        x = np.array([1., -4., -3., np.nan, np.nan, np.nan])
        v, groups = summarize(np.arange(6)*3, np.array([0,1,1,0,0,-1]), x,
                              np.array([400]*4+[299,299]), 288)
        self.assertEqual((v["absent"],v["censored"],v["unknown"],v["n"]), (1,1,1,3))
        self.assertEqual((v["chain_count"],v["chain_max"],v["first_loss_mean"]), (1,2,-4))
        self.assertEqual(groups[0].tolist(),[1])
        boundary, _ = summarize(np.array([12]), np.array([1]), np.array([np.nan]),
                                np.array([300]), 288)
        self.assertEqual((boundary["censored"], boundary["unknown"]), (0, 1))

    def test_empty_chain(self):
        from exp04_tables import summarize
        x = np.ones(2)
        v, _ = summarize(np.arange(2)*3, np.array([0,1]), x, np.array([500,500]), 288)
        self.assertIsNone(v["first_loss_mean"])
        self.assertEqual(v["chain_count"],0)

    def test_pair_masks(self):
        from exp04_tables import matched
        x = matched(np.array([-100., -10., np.nan]), np.array([np.nan, 8., 5.]))
        self.assertEqual((x["paired"],x["top"],x["rest"]), (1,-10.,10.))


    def test_announcement_time_and_symbol(self):
        from exp04_tables import notices
        doc = dict(t_pub=123456, title="Binance Will Delist ABC, B and BCD on 2026-01-15", url="test")
        self.assertEqual(list(notices([doc, doc], 123457)), ["ABCUSDT", "BUSDT", "BCDUSDT"])
        self.assertEqual(len(notices([doc, doc], 123457)["BUSDT"]), 1)
        self.assertEqual(notices([doc],123456), {})
        self.assertEqual(notices([dict(doc,title="Binance Futures Will Delist X")],123457), {})


class PortableTests(unittest.TestCase):
    def test_bad_csv_fails(self):
        from verify_exp04_audit import check
        e = np.array([0,3,6,9,12,15])
        ids = np.array([0,1,1,1,1,-1])
        x = np.array([np.nan,-1.,-2.,0.,np.nan,np.nan])
        row, _ = __import__("exp04_tables").summarize(e, ids, x, np.full(6,12), 3)
        check(row,e,ids,x,np.full(6,12),3)
        for k in ("n", "absent", "loss001", "chain_count", "mean", "median", "trim"):
            with self.assertRaises(ValueError):
                check(dict(row, **{k:123}),e,ids,x,np.full(6,12),3)

    def test_archive_integrity(self):
        from verify_exp04_audit import integrity
        import json
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root/"run.txt"
            f.write_text("abc")
            (root/"sha256.json").write_text(json.dumps({"run.txt":a.sha(f)}))
            integrity(root)
            f.write_text("ab")
            with self.assertRaises(ValueError):
                integrity(root)


class ReportTests(unittest.TestCase):
    def test_empty_display(self):
        from exp04_report import number, percentage
        self.assertEqual(number(""),"—")
        self.assertEqual(percentage(0,0),"—")
        self.assertEqual(percentage(2,4),"50.00%")

    def test_scope(self):
        from exp04_report import primary
        data = [dict(method=str(k),minutes="1440",scope="all") for k in range(7)]
        self.assertEqual(len(primary(data+[dict(data[0],scope="full")],"all")),7)
        with self.assertRaises(ValueError):
            primary(data+[data[0]],"all")


    def test_removal_half_open(self):
        from exp04_tables import overlaps
        self.assertEqual(overlaps(np.array([0,1,2,300]), 288).tolist(), [False, True, True, False])
