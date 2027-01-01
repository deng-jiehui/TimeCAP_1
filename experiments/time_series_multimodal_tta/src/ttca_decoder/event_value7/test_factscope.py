"""The publication and forecast clock are distinct."""
import unittest
import numpy as np
from value_factscope import required,expressed
from value_fragmentindex import spans


class TextGuards(unittest.TestCase):
    def test_assertion_tokens_do_not_count_themselves(self):
        must=required('Is the GFS 18Z outlook wet?')
        self.assertEqual(must,{'gfs','18z'})
        self.assertFalse(must<=expressed('PUB','Rain forecast','showers after 18z'))
        self.assertFalse(must<=expressed('GFSX','summary','18Z'))
        self.assertTrue(must<=expressed('station','GFS report','At 18z, showers.'))

    def test_no_implicit_named_series(self):
        self.assertEqual(required('a later release mentions rain'),set())
        self.assertEqual(required('A CDC survey reports H3N2.'),{'cdc','h3n2'})

    def test_fragment_offsets(self):
        p=np.array([0,2,2,5])
        np.testing.assert_array_equal(spans([0,2],p,4),[4,5,6,7,8])
        np.testing.assert_array_equal(spans([1],p,4),[])
        np.testing.assert_array_equal(spans([],p,4),[])
        np.testing.assert_array_equal(spans([2,0],p,0),[2,3,4,0,1])


if __name__=='__main__':unittest.main()
