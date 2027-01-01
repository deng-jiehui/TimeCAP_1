import unittest
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from value_branches import infer


class Marginal(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(2026)
        x=rng.normal(size=(180,6)).astype(np.float32)
        y=(x[:,0]+x[:,2]+x[:,5]>.1).astype(int)
        self.model=ExtraTreesClassifier(n_estimators=7,min_samples_leaf=4,n_jobs=1,random_state=2026).fit(x,y)
        self.labels=np.array([-1,-1,0,1,1,2])
        self.free=x[:15,:2]
        self.receipt=x[:15,2:]
        self.offset=np.zeros((15,2))
        self.slope=np.ones((15,2))

    def evaluate(self,x):
        return infer(self.model,self.free,x,self.labels,self.offset,self.slope,3)

    def test_visible_and_hidden(self):
        u=self.evaluate(self.receipt)
        gold=self.model.predict_proba(np.column_stack([self.free,self.receipt]))
        np.testing.assert_allclose(u['complete'],gold)
        empty=self.evaluate(np.full_like(self.receipt,np.nan))
        for k in ('base','option','count','dispersion'):np.testing.assert_array_equal(empty[k],u[k])
        for j in range(3):np.testing.assert_allclose(empty['opened'][:,j],u['base'])
        np.testing.assert_allclose(empty['complete'],u['base'])

    def test_intervening_one_path_does_not_touch_other_paths(self):
        original=self.evaluate(self.receipt)
        change=self.receipt.copy()
        change[:,1:3]*=-5.
        after=self.evaluate(change)
        for k in ('base','dispersion','option','count'):np.testing.assert_array_equal(original[k],after[k])
        for k in (0,2):np.testing.assert_array_equal(original['opened'][:,k],after['opened'][:,k])
        self.assertGreater(abs(original['opened'][:,1]-after['opened'][:,1]).max(),.001)
