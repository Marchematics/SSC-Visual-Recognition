import unittest
import numpy as np
import torch
from ssc_review_exact_search_20261127 import search


class ExactSearchTests(unittest.TestCase):
    def test_integer_hamming_and_self_exclusion(self):
        x=np.array([[1]*8,[1]*8,[-1]*8,[1,-1]*4],dtype='f4')
        y=np.array([0,0,1,1]);ids=np.arange(4)
        actual,_=search(torch.tensor(x),y,torch.tensor(x),y,True,ids,ids)
        perm=np.random.default_rng(2718).permutation(4)
        expected=[]
        for i in range(4):
            distances=(x[i]!=x[perm]).sum(1)
            distances[perm==i]=9
            order=np.argsort(distances,kind='stable')
            relevant=(y[perm[order]]==y[i])&(perm[order]!=i)
            expected.append((relevant*np.cumsum(relevant)/np.arange(1,5)).sum())
        np.testing.assert_allclose(actual,expected,atol=1e-7)

    def test_disjoint_queries(self):
        gallery=torch.tensor([[1.]*8,[-1.]*8])
        ap,recall=search(gallery,np.array([0,1]),gallery,np.array([0,1]),True)
        np.testing.assert_array_equal(ap,np.ones(2))
        self.assertTrue(recall.all())


if __name__=='__main__':
    unittest.main()
