"""Remote-only tests for prospective selection and partition bookkeeping."""
import unittest
import numpy as np
from ssc_review_prospective_20261127 import partition, simultaneous


class ProspectiveTests(unittest.TestCase):
    def test_partition_is_disjoint_and_complete(self):
        y=np.repeat(np.arange(100),500);v=np.repeat(np.arange(100),100)
        p=partition(y,v);gallery=set(p['gallery_ids'])
        self.assertEqual(len(gallery),2000)
        classes=[];query=[]
        for group,n in [('source',64),('proxy',16),('final',20)]:
            item=p['groups'][group];classes+=p['class_ids'][group]
            self.assertEqual(len(item['fit_ids']),400*n)
            self.assertEqual(len(item['calibration_ids']),100*n)
            self.assertFalse(set(item['fit_ids'])&set(item['calibration_ids']))
            self.assertEqual(len(item['query_ids']),80*n)
            self.assertFalse(gallery&set(item['query_ids']))
            query+=item['query_ids']
        self.assertEqual(sorted(classes),list(range(100)))
        self.assertEqual(len(set(query)),8000)
        self.assertEqual(set(query)|gallery,set(range(10000)))

    def test_constant_losses_have_exact_zero_width(self):
        ref={'source':np.ones((4,40)),'proxy':np.ones((4,20))}
        labels={'source':np.repeat(np.arange(4),10),'proxy':np.repeat(np.arange(2),10)}
        candidates={'128':{g:x-.02 for g,x in ref.items()},
                    '256':{g:x+.03 for g,x in ref.items()}}
        a=simultaneous(ref,candidates,labels,resamples=100)
        self.assertAlmostEqual(a['rows']['128']['upper95'],.02)
        self.assertEqual(a['rows']['256']['upper95'],0.)
        self.assertEqual(len(a['receivers']),8)

    def test_simultaneous_family_cannot_narrow_same_draws(self):
        rng=np.random.default_rng(17)
        ref={'source':rng.random((4,40))}
        labels={'source':np.repeat(np.arange(4),10)}
        one={'128':{'source':rng.random((4,40))}}
        two={**one,'256':{'source':rng.random((4,40))}}
        a=simultaneous(ref,one,labels,resamples=200)
        b=simultaneous(ref,two,labels,resamples=200)
        self.assertGreaterEqual(b['rows']['128']['upper95'],a['rows']['128']['upper95'])


if __name__=='__main__':unittest.main()
