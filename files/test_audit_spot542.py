import unittest
import numpy as np
import audit_spot542 as audit


class AuditTests(unittest.TestCase):
    def test_gap_and_invalid_prices_reset(self):
        t = np.arange(6)*audit.STEP
        bars = np.column_stack([t,*([np.ones(6)]*4)])
        bars[1,2] = 0.
        self.assertEqual([len(b) for b in audit.blocks(bars[[0,1,2,3,5]])],[1,2,1])

    def test_labels_and_boundaries(self):
        leg = (0,24,8)
        self.assertEqual(audit.hit(leg,100,130,8,31,105,124),(True,True,True))
        self.assertFalse(audit.hit(leg,100,130,9,25,105,130)[0])
        self.assertFalse(audit.hit(leg,100,130,6,25,110,130)[0])
        self.assertFalse(audit.hit(leg,100,130,6,32,105,130)[2])
        self.assertFalse(audit.hit(leg,100,130,6,25,105,123)[2])

    def test_production_stream_and_random_months(self):
        n = 1700
        t = np.arange(n)
        c = np.exp(0.012*np.random.default_rng(78).normal(size=n).cumsum())
        o = np.r_[1.,c[:-1]]
        b = np.column_stack((t*audit.STEP,o,np.maximum(o,c)*1.01,np.minimum(o,c)*.99,c))
        months = t//180
        rows,legs,_,_ = audit.replay("TEST",b,np.random.default_rng(0),months,reps=2)
        entries = [r[2] for r in rows if r[0]==0]
        self.assertGreater(len(entries),0)
        for r in (1,2):
            picks = [x[2] for x in rows if x[0]==r]
            self.assertEqual(sorted(months[picks]),sorted(months[entries]))
            self.assertEqual(len(picks),len(set(picks)))
        state = {}
        events = []
        for j in range(367,n+1,17):
            events.extend(audit.live.advance(state,b[max(0,j-1000):j]))
        events.extend(audit.live.advance(state,b[-1000:]))
        self.assertEqual([e["t"] for e in events if e["kind"]=="start"],entries)
        self.assertEqual(sorted(e["t"] for e in events if e["kind"]=="end"),
                         sorted(x[3] for x in rows if not x[0] and x[3]>=0))

    def test_costs_on_both_sides(self):
        self.assertAlmostEqual(audit.FEE, .9985/1.0015)

    def test_two_entries_one_leg_and_unknown_tail(self):
        import pandas as pd
        row = dict(known=True,early=True,end=90,net=5.,full=True,timed=True,
                   lag=4.,leg="BTC-30",retained=90.)
        s = audit.metrics(pd.DataFrame([row,row,dict(row,known=False,early=False,
                                                      full=False,leg="",net=-3.)]))
        self.assertEqual((s["entries"],s["scored"],s["early"],s["legs_full"]),(3,2,2,1))
        self.assertAlmostEqual(s["avg"],7/3)
