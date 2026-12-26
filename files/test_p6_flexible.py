import unittest
import pandas as pd
import audit_p6_flexible as f


class Flexible(unittest.TestCase):
    def setUp(self):
        self.d = f.order(pd.DataFrame(dict(entry=[4,4,4,8,24],sym=list("CBADA"),
            original=True,active=False,prob=[.1,.01,.01,.05,.2],value=[.1,.1,.1,.1,-.1],
            leg=[1,-1,1,-1,1],hit=[True,False,True,False,True])))

    def test_counts_are_online(self):
        self.assertEqual(self.d.sym.tolist(),list("ABCDA"))
        self.assertEqual(self.d.prior.tolist(),[0,0,0,3,0])
        self.assertEqual(self.d.simultaneous.tolist(),[3,3,3,1,1])
        self.assertEqual(self.d.trailing.tolist(),[3,3,3,4,5])
        later = self.d.copy()
        later.loc[later.entry==24,"entry"] = 28
        self.assertEqual(f.order(later).trailing.iloc[-1],2)
        subset = f.order(self.d[self.d.entry<=4])
        self.assertEqual(subset.number.tolist(),[1,2,3])

    def test_extension_and_zero(self):
        s = dict(f.streams(self.d,True))
        self.assertEqual(s["quality"].sym.tolist(),["C","D"])
        self.assertEqual(len(s["extend"]),5)
        self.assertEqual(s["simultaneous"].sym.tolist(),["C"])
        self.assertEqual(s["later"].sym.tolist(),["D"])
        self.assertEqual(len(s["added"]),2)

    def test_random_duplicate(self):
        self.assertAlmostEqual(f.expected(self.d,self.d.iloc[[0,4]]),1+1/3)
        self.assertEqual(f.expected(self.d,self.d),2)
