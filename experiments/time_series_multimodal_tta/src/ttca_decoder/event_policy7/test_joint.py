"""One-time review rehearsal uses generated arrays and never opens archive outcomes."""
import unittest
from unittest.mock import patch
import numpy as np
from joint_review import collect,run
from policy_eval import ARMS,PRIMARY,EXTRA
from reject import NAMES,PAIRS,fit_profile,trust,route_volume
from study_config import SPEC,load_config


class Joint(unittest.TestCase):
    def test_no_support(self):
        p=np.full((8,2),.5)
        y=np.arange(8)%2
        x=np.ones((8,4,5))
        shift=np.zeros((8,4,2))
        beta,n=fit_profile(p,y,shift,x)
        self.assertEqual(n,0)
        self.assertFalse(beta.any())
        shift[:,:]=[1,-1]
        a,n=fit_profile(p,y,shift,x)
        b,m=fit_profile(p,y,shift[:,:1],x[:,:1])
        self.assertEqual(n,m)
        np.testing.assert_allclose(a,b)
    def test_synthetic(self):
        rng=np.random.default_rng(2026)
        bank,labels={},{}
        arms=ARMS+NAMES
        self.assertEqual(len(set(arms)),len(arms))
        for t,s in SPEC.items():
            k=len(s["classes"])
            n=36
            p=rng.dirichlet(np.ones(k),size=(len(arms),3,n))
            bank[t]=dict(dates=np.arange(n),p=p,pred=p.argmax(-1),arms=arms)
            labels[t]=np.arange(n)%k
        out=collect(bank,labels,"paper",load_config(),24)
        self.assertEqual(len(out["metrics"]),len(arms)*8)
        self.assertEqual(len(out["published"]),len(arms)*8)
        self.assertEqual(len(out["paired"]),len(PRIMARY+EXTRA+PAIRS)*8*3)
        self.assertTrue(all(len({tuple(row) for row in rows})==1 for rows in out.values()))
        from report_tables import comparison, TASK
        by_arm=lambda key:{(r["task"],r["arm"]):r for r in out[key]}
        summary=comparison(by_arm("metrics"),by_arm("published"))
        for task in (*SPEC,"equal7"):
            self.assertTrue(any(line.startswith("| "+TASK[task]+" |") for line in summary))
    def test_approval(self):
        with patch("joint_review.RUN") as root,patch("joint_review.open_reference") as fn:
            r=root.__truediv__.return_value.__truediv__.return_value
            r.exists.return_value=False
            r.__truediv__.return_value.exists.return_value=False
            with self.assertRaises(PermissionError):
                run("paper")
            fn.assert_not_called()


if __name__=="__main__":
    unittest.main()
