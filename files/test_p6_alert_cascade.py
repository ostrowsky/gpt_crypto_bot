import unittest
import numpy as np
import pandas as pd
import audit_p6_alert_cascade as m


class Cascade(unittest.TestCase):
    def test_prefix(self):
        z = np.random.default_rng(0).uniform(1,2,(550,6))
        i = np.array([400])
        ref = m.features(z,i)
        z[400:] *= 100
        np.testing.assert_array_equal(ref,m.features(z,i))

    def test_censor(self):
        t = m.jan(2024)
        d = pd.DataFrame(dict(entry=[t-30]*4, exit=[t-1,t,t-5,t-2],
                              ready=[2024,2024,2025,2024], known=[True,True,True,False]))
        self.assertEqual(m.train_mask(d,2024).tolist(),[True,False,False,False])

    def test_random_duplicate_leg(self):
        d = pd.DataFrame(dict(month=[1,1,1,2,2],sym=["X"]*5,leg=[1,1,-1,1,-1],
                              keep=[True,False,False,True,False]))
        self.assertAlmostEqual(m.random_legs(d,d.leg>=0),5/6)
        self.assertEqual(m.unique(d[d.leg>=0]),1)
        d["P6A"] = [True,False,False,False,False]
        self.assertEqual(m.random_legs(d,d.leg>=0,True),1)
