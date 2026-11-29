"""Remote-only exact-search and fixed-shape message tests."""
import unittest
import numpy as np
import torch
from ssc_review_paired_geometry_20261127 import search,encode
from ssc_review_exact_search_20261127 import search as original
from ssc_review_prospective_20261127 import Joint


class PairedGeometryTests(unittest.TestCase):
    def test_uniform_equals_original_exact_hamming(self):
        x=torch.tensor(np.random.default_rng(3).choice([-1.,1.],size=(20,16)),dtype=torch.float32)
        y=np.repeat(np.arange(4),5);ids=np.arange(20)
        a,_=search(x,y,x,y,8,4,query_ids=ids,gallery_ids=ids)
        b,_=original(x,y,x,y,True,ids,ids)
        np.testing.assert_array_equal(a,b)

    def test_weighted_xor_matches_dot_ranking(self):
        x=np.random.default_rng(9).choice([-1.,1.],size=(20,16)).astype('f4')
        y=np.repeat(np.arange(4),5);perm=np.random.default_rng(2718).permutation(20)
        ap,_=search(torch.tensor(x),y,torch.tensor(x),y,8,1)
        expected=[]
        for q,label in zip(x,y):
            delta=q!=x[perm];distance=4*delta[:,:8].sum(1)+delta[:,8:].sum(1)
            rel=y[perm[np.argsort(distance,kind='stable')]]==label
            expected.append((rel*np.cumsum(rel)/np.arange(1,21)).sum()/5)
        np.testing.assert_allclose(ap,expected,atol=1e-7)

    def test_fixed_shape_encoding_is_cohort_independent(self):
        torch.manual_seed(2);basis=torch.randn(768,128);model=Joint(basis)
        x=torch.randn(270,768)
        _,a=encode(x,basis,model);_,b=encode(x[:17],basis,model)
        np.testing.assert_array_equal(a[:17],b)


if __name__=='__main__':unittest.main()
