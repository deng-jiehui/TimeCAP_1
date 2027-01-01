"""Claim, query and row-alignment tests with no archive/model dependencies."""
from unittest import TestCase
import numpy as np
from value_factedit import (arms,switch,essential,protect,MISTAKE,AUTHORED,RAW,MECHANICAL)


class TestFactEdit(TestCase):
    def test_silence_or_change_in_direction(self):
        x=np.array([np.nan,.2,.1,-.8,-.3])
        y=np.array([.45,.6,-.1,np.nan,-.8])
        np.testing.assert_array_equal(essential(x,y),[0,0,1,1,0])

    def test_office_missing_and_empty(self):
        x=np.array([[.3,.8],[.2,np.nan],[.1,.4]])
        ok=np.array([[1,1],[1,1],[1,1]],bool)
        y,h=switch(x,ok,np.array([0,0,1]),np.array([1,1,-1]))
        np.testing.assert_equal(y,np.array([[.8,np.nan],[np.nan,np.nan],[np.nan,np.nan]]))
        np.testing.assert_array_equal(h,[[1,0],[1,0],[0,0]])
        with self.assertRaises(AssertionError):
            switch(x,ok,np.array([0,-1,1]),np.array([1,1,-1]))
        z=np.empty((3,0))
        self.assertEqual(switch(z,z.astype(bool),np.full(3,-1),np.full(3,-1))[1].shape,(3,0))

    def test_no_claim_mismatch(self):
        rows=[dict(form=v,topic='b',arm=MISTAKE,fact='same assertion')for v in (AUTHORED,RAW,MECHANICAL)]
        cols={RAW:[1],MECHANICAL:[2]}
        keys=np.array([0,-1,0])
        views=dict(arms(keys,rows,cols))
        np.testing.assert_array_equal(views[RAW],[1,-1,1])
        np.testing.assert_array_equal(views[MECHANICAL],[2,-1,2])
        rows[1]['fact']='opposite assertion'
        with self.assertRaises(AssertionError):list(arms(keys,rows,cols))

    def test_control_cannot_perturb_base_on_miss(self):
        z=np.arange(8).reshape(2,2,2)
        out=protect(z,np.array([[True,False],[False,True]]))
        np.testing.assert_array_equal(out[0,0],z[0,0])
        np.testing.assert_array_equal(out[0,1],np.zeros(2))
        np.testing.assert_array_equal(out[1,0],np.zeros(2))
        np.testing.assert_array_equal(out[1,1],z[1,1])
