import unittest
import tempfile
from pathlib import Path
import verify_exp01 as v


class Audit(unittest.TestCase):
    def test_V1(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/"x").write_text("x")
            for name in ("../x","x"):
                with self.assertRaises(ValueError):
                    v.check(p,name,"0"*64)

    def test_V2(self):
        r = dict(net=-.066,trades=[[1,1,2,100,100,.3,.066,False,-.066]])
        v.audit(r,[1],22)
        for field,value in ((0,2),(1,0),(5,.4),(6,0),(8,0)):
            old = r["trades"][0][field]
            r["trades"][0][field] = value
            with self.assertRaises(ValueError):
                v.audit(r,[1],22)
            r["trades"][0][field] = old

    def test_V3(self):
        self.assertAlmostEqual(v.drawdown([100,120,90,110]),25)
