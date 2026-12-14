"""Acceptance tests for EXP-04 exact frozen replay."""
import unittest
import numpy as np
import exp04_replay as r


class GateTests(unittest.TestCase):
    def test_strict(self):
        arr = np.array([np.nan,1.0],dtype=np.float32)
        r.exact("gain",arr,arr.copy(),50)
        for bad in (np.array([0,1],dtype="f"),np.nextafter(arr,np.float32(2)),arr.astype(float)):
            with self.assertRaises(ValueError):
                r.exact("gain",arr,bad,50)
        with self.assertRaisesRegex(ValueError, "leaders"):
            r.exact("leaders",np.array([2,1]),np.array([1,2]),10)

    def test_partial_window(self):
        labels = np.ones((2,9),np.float32)
        z = r.censor(labels,np.array([0,1]),96)
        self.assertTrue(np.isnan(z[:,7:]).all())
        self.assertTrue(np.isfinite(z[:,6]).all())
        self.assertTrue(np.isfinite(labels).all())

    def test_order_and_ties(self):
        t = np.array([0,0,0,2])
        ids = np.array([1,2,3,5])
        labels = np.ones((4,9),np.float32)
        labels[2,0] = np.nan
        leader, gain = r.baskets(t,ids,np.array([4.,4.,2.,1.]),labels,0,3)
        self.assertEqual(leader.tolist(),[1,-1,5])
        self.assertEqual(gain[0,0,0],1)
        self.assertTrue(np.isnan(gain[0,1,0]))
        self.assertTrue(np.isnan(gain[1]).all())
        self.assertEqual(gain.dtype, np.float32)

    def test_bad_digest(self):
        from pathlib import Path
        with self.assertRaises(ValueError):
            r.a.verify(Path(__file__), "bad")

class ReviewTests(unittest.TestCase):
    def test_runs_and_distinct_gaps(self):
        from exp04_endings import runs
        self.assertEqual(runs([9,0,3,12,15,24]),[2,3,1])
        self.assertEqual(runs([0,6,12]),[1,1,1])

    def test_suffix(self):
        from exp04_endings import lever
        self.assertEqual(lever(['BULLUSDT','BEARUSDT','JUPUSDT','SYRUPUSDT','ADAUPUSDT']),
                         {'BULLUSDT','BEARUSDT'})

    def test_catalog(self):
        from exp04_endings import decode
        self.assertEqual(decode("Binance Will Delist A, B and C on 2024-03-01"),
                         (["AUSDT","BUSDT","CUSDT"],"2024-03-01"))
        self.assertEqual(decode("Notice of Removal of Spot Trading Pairs - 2024-03-01"),([],None))
        self.assertEqual(decode("Binance Futures Will Delist ABC on 2024-03-01"),([],None))
        self.assertEqual(decode("Binance Will Delist ABC on 2024-03-01"),
                         (["ABCUSDT"],"2024-03-01"))

    def test_published_and_seen(self):
        from exp04_endings import availability
        self.assertEqual(availability([],100),("UNKNOWN","UNKNOWN"))
        self.assertEqual(availability([(100,110,'u')],100),("NOT_BEFORE","NOT_BEFORE"))
        self.assertEqual(availability([(99,105,'u')],100),("BEFORE","NOT_BEFORE"))
        self.assertEqual(availability([(99,None,'u')],100),("BEFORE","UNKNOWN"))

    def test_mixed(self):
        from exp04_endings import hybrid
        self.assertIsNone(hybrid("END",""))
        self.assertEqual(hybrid("END","20"),-10000.)
        self.assertEqual(hybrid("LONG","20"),20.)

class FeatureTests(unittest.TestCase):
    def test_beta_causal(self):
        import exp04_features as f
        x = np.sin(np.arange(180)/7)
        y = 3*x
        v = f.beta(x,y)
        self.assertTrue(np.isnan(v[118]))
        self.assertAlmostEqual(v[119],3.)
        y[120:] = 1
        self.assertAlmostEqual(f.beta(x,y)[119],3.)
        self.assertTrue(np.isnan(f.beta(np.ones(180),y)).all())

    def test_hourly(self):
        import exp04_features as f
        t = np.delete(np.arange(60),17)
        p = np.exp(t/120)
        v = f.returns(t,p,5)
        self.assertTrue(np.isnan(v[:3]).all())
        self.assertAlmostEqual(v[3],0.1)

    def test_delay_and_gap(self):
        import exp04_features as f
        # decision at 0, planned entry at 1, gap starts at 2
        t = np.array([0,1,4,5])
        p = np.array([1.,10.,15.,13.])
        self.assertTrue(np.isnan(f.partial(t,p,p*2,np.array([0]),10)[0]))
        v = f.partial(t,p,p*2,np.array([0,1]),300)
        self.assertEqual(v[0],10000)
        self.assertTrue(np.isnan(v[1]))

    def test_early_arrival(self):
        import exp04_features as f
        # hour ending at 12 is first available at tick 12
        self.assertEqual(f.hours(np.array([11,12,23,24])).tolist(),[-1,0,0,1])

class DecileTests(unittest.TestCase):
    def test_membership_and_tie(self):
        import exp04_deciles as d
        self.assertEqual(d.bins(11).tolist(),[0,0,1,2,3,4,5,6,7,8,9])
        a = d.ranks(np.array([[1.,2.,2.,np.nan]]))
        np.testing.assert_allclose(a[0],[0,.75,.75,np.nan])
        self.assertTrue(np.isnan(d.ranks(np.array([[1.,np.nan]]))).all())

    def test_overlap(self):
        import exp04_deciles as d
        v = np.ones((1,11))
        np.testing.assert_allclose(d.risk(v,2),np.full((1,11),2/11))
        v[0,1] = np.nan
        self.assertTrue(np.isnan(d.risk(v,2)).all())

    def test_caliper(self):
        import exp04_deciles as d
        x = np.array([[[0.,0.,0.,0.],[.4,0.,0.,0.],[.2,0.,0.,0.],[.2,0.,0.,0.]]])
        self.assertEqual(d.match(x,np.array([[0,1]])).tolist(),[[2,2]])
        x[0,2:,0] = .61
        self.assertEqual(d.match(x,np.array([[0,1]])).tolist(),[[-1,-1]])
        x[0,2:] = np.nan
        self.assertEqual(d.match(x,np.array([[0,1]])).tolist(),[[-1,-1]])

    def test_labels_cannot_change_selection(self):
        import exp04_deciles as d
        x = np.zeros((1,11,8))
        x[0,:,3] = np.arange(11)/10000.  # raw H04 stores fractional returns
        order = np.arange(11)[None,:]
        controls = np.array([[2,2]])
        y = np.arange(11.)[None,:]
        kw = dict(order=order, control=controls, x=x, score=y, weights=np.ones_like(y)*2/11,
                  cost=np.zeros_like(y), alt=y, stress=y, hybrid=y, btc=np.array([2.]), bcost=0.)
        s = d.compute(y=y,**kw)
        self.assertEqual(s["d1"][0],.5)
        self.assertEqual(s["adv"][0],-1.5)
        self.assertEqual(s["hhi"][0],1.)
        self.assertEqual(s["past24_rest"][0],5.)

        y[0,0]=np.nan
        s = d.compute(y=y,**kw)
        self.assertTrue(np.isnan(s["adv"][0]))
        self.assertEqual(s["p"][0],1.)
        self.assertEqual(s["past24_rest"][0],5.)

    def test_packed(self):
        import exp04_deciles as d
        n = np.array([11,10,9])
        ii, row, col = d.pack(n,np.array([0]))
        self.assertEqual(ii.tolist(),list(range(11)))
        self.assertEqual(row.tolist(),[0]*11)
        self.assertEqual(col.tolist(),list(range(11)))

    def test_block_rule(self):
        from exp04_inference import daily_blocks
        x = np.ones((31*14*96,3))
        x[1,0] = np.nan
        day, blocks = daily_blocks(x)
        self.assertEqual(len(blocks),30)
        self.assertEqual(np.isfinite(day[:,1]).sum(),31*14-1)
        self.assertTrue(np.allclose(blocks,1))

    def test_primary(self):
        from exp04_inference import holm, decide
        self.assertAlmostEqual(holm([.01,.011,.2,1.])[1],.04)
        self.assertEqual(decide(29,.001,[1,2,3],[2,3,4]),"INCONCLUSIVE")
        self.assertEqual(decide(30,.001,[1,2,3],[2,3,4]),"RESEARCH_ONLY")
        self.assertEqual(decide(30,.4,[-2,0,3],[-.5,1,4]),"CLOSED")
        self.assertEqual(decide(30,.4,[-2,0,3],[0,1,4]),"INCONCLUSIVE")

class FindingsTests(unittest.TestCase):
    def test_unavailable(self):
        from exp04_findings import fmt
        self.assertEqual(fmt(""),"—")
        self.assertEqual(fmt(None),"—")
        self.assertEqual(fmt(0),"0.00")

    def test_order(self):
        from exp04_findings import line
        data = [dict(decile=i,net22=i,method="ridge",scenario="base") for i in range(10,0,-1)]
        self.assertEqual(line(data,"ridge"),list(range(1,11)))
        with self.assertRaises(ValueError):
            line(data[:-1],"ridge")
