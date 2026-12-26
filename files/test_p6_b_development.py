import unittest
import numpy as np
import pandas as pd
import audit_p6_b_development as b


class Development(unittest.TestCase):
    def test_week_prefix_and_gap(self):
        z = np.ones((200,6))
        z[:,0] = np.arange(len(z))
        z[168,4] = 2
        z[169:,4] = 12
        e = np.array([169])
        self.assertAlmostEqual(b.btc_week(z,e)[0],np.log(2))
        self.assertEqual(b.btc_week(np.delete(z,5,axis=0),e)[0],0)

    def test_gates_and_delays(self):
        d = pd.DataFrame(dict(entry=[100,200,300,400,500],
                              P6A=[True,True,False,False,False],
                              b=[np.nan,np.nan,.9,.63,.59],
                              value=[.1,.4,.5,.5,.5], cycle=[.1,.1,0,0,0],
                              gate=.8,rescue=[0,0,0,0,1],wait=[0,0,0,2,4],
                              known=True,leg=-1,hit=False,net=.1,
                              newknown=True,newleg=-1,newhit=False,newnet=-.1))
        out = dict(b.variants(d))
        self.assertEqual(out["B"].index.tolist(),[0,1,2])
        self.assertEqual(out["specialist"].index.tolist(),[1,2])
        self.assertEqual(out["rescue"].index.tolist(),[0,1,2,4])
        self.assertEqual(out["confirm"].time.tolist(),[100,200,300,402])
        self.assertEqual(out["joint"].time.tolist(),[200,504])

    def test_cannot_replace_lost_cycle(self):
        d = pd.DataFrame(dict(sym=["X","Y","Z"],known=True,leg=[3,-1,-1],
                              hit=[True,False,False],net=.01,entry=0,time=0))
        s = d.iloc[:1].copy()
        s["leg"] = 5
        result = b.measure(s,d,d)
        self.assertEqual(result[7:10],[0,1,1])
        self.assertFalse(result[-1])
