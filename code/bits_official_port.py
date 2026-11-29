"""Single-label NumPy port of the published BITS class-incremental algorithm.

Reference: yxinwang/BITS, c45e38d8fade2fdaedb15fde67e3d4df0eddfea5,
codes/train_BITS.m (MIT). Per-class sufficient statistics exploit one-hot
labels; they evaluate the same DCC and two-step hash-function updates.
"""
import math
import numpy as np


COMMIT = 'c45e38d8fade2fdaedb15fde67e3d4df0eddfea5'


def hadamard(n):
    if not isinstance(n, int) or n < 1 or n & (n-1):
        raise ValueError('Hadamard order must be a positive power of two')
    h = np.ones((1, 1), dtype=np.float64)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def adaptive_width(classes):
    if not isinstance(classes, int) or classes < 1:
        raise ValueError('positive class count required')
    f = 1 << (max(classes, 2)-1).bit_length()
    while (1 << f) < classes * sum(math.comb(f, i) for i in range(max(0, (f//2-1)//4)+1)):
        f *= 2
    return f


class BITS:
    def __init__(self, dimension, classes, seed=0):
        if min(dimension, classes) < 1 or seed < 0:
            raise ValueError('invalid dimensions or seed')
        self.dimension, self.classes, self.seed = dimension, classes, seed
        self.seen = 0
        self.ht = np.empty((0, 0), dtype=np.float64)
        self.m1 = np.empty((dimension, 0), dtype=np.float64)
        self.m2 = np.zeros((dimension, dimension), dtype=np.float64)
        self.m3 = np.empty((dimension, 0), dtype=np.float64)
        self.unit_sum = np.zeros((classes, dimension), dtype=np.float64)
        self.count = np.zeros(classes, dtype=np.int64)
        self.weight = None

    def fit_chunk(self, features, labels, initial_xw2=None):
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if (x.ndim != 2 or not len(x) or x.shape[1] != self.dimension
                or not np.isfinite(x).all() or y.shape != (len(x),)
                or not np.issubdtype(y.dtype, np.integer)
                or y.min() < 0 or y.max() >= self.classes):
            raise ValueError('invalid chunk')
        now = int(y.max())+1
        if now < self.seen or set(np.unique(y[y >= self.seen])) != set(range(self.seen, now)):
            raise ValueError('new classes must arrive in dense ID order')
        norm = np.linalg.norm(x, axis=1)
        if np.any(norm == 0):
            raise ValueError('official L2 normalization requires nonzero source rows')
        unit = x/norm[:, None]
        old_bits = self.ht.shape[1]
        width = adaptive_width(now) if now > self.seen else old_bits
        if old_bits and width not in (old_bits, 2*old_bits):
            raise ValueError('official BITS extends the code by at most a factor of two per chunk')
        if now > self.seen:
            ht_old = np.tile(self.ht, (1, 2)) if width == 2*old_bits else self.ht
            if not self.seen:
                ht_old = np.empty((0, width), dtype=np.float64)
            self.ht = np.vstack((ht_old, hadamard(width)[self.seen:now]))
            self.m1 = np.pad(self.m1, ((0, 0), (0, now-self.seen)))
        binary = self.ht[y].copy()
        e1, e2 = (width-8)/(4*width), (3*width+8)/(4*width)
        iterations = {}
        for label in np.unique(y):
            ix = np.flatnonzero(y == label)
            self.unit_sum[label] += unit[ix].sum(0)
            self.count[label] += len(ix)
            center = self.ht[label]
            z = (1 + width*(e1*(unit[ix]@self.unit_sum[label])+e2*self.count[label]))[:, None]*center
            b = binary[ix].copy()
            for iteration in range(10):
                before = b.copy()
                product = b@center
                for bit in range(width):
                    previous = b[:, bit].copy()
                    others = product-previous*center[bit]
                    b[:, bit] = np.sign(z[:, bit]-others*self.count[label]*center[bit])
                    product += (b[:, bit]-previous)*center[bit]
                if np.linalg.norm(b-before) < 1e-6*np.linalg.norm(before):
                    break
            binary[ix] = b
            iterations[str(int(label))] = iteration+1
            self.m1[:, label] += x[ix].sum(0)
        self.m2 += x.T@x
        if old_bits and width == 2*old_bits:
            self.m3 = np.tile(self.m3, (1, 2))
        elif not old_bits:
            self.m3 = np.zeros((self.dimension, width), dtype=np.float64)
        self.m3 += x.T@binary
        if initial_xw2 is None:
            # The official MATLAB runner resets its RNG at each chunk. The port
            # records NumPy's seeded generator, keeping model initialization fixed.
            xw2 = np.random.default_rng(self.seed).normal(size=(now, width))
        else:
            xw2 = np.array(initial_xw2, dtype=np.float64, copy=True)
            if xw2.shape != (now, width) or not np.isfinite(xw2).all():
                raise ValueError('invalid hash-function initialization')
        ridge = self.m2+.01*np.eye(self.dimension)
        for _ in range(10):
            rhs = self.m1+self.m3@xw2.T
            xw1 = np.linalg.solve(ridge, rhs)
            xw1 = np.linalg.solve(np.eye(now)+xw2@xw2.T, xw1.T).T
            xw2 = np.linalg.solve(xw1.T@self.m2@xw1+.01*np.eye(now), xw1.T@self.m3)
        self.weight = xw1@xw2
        self.seen = now
        if not np.isfinite(self.weight).all():
            raise ValueError('nonfinite fitted hash function')
        return binary, {'classes_seen': now, 'bits': width, 'rows': len(x),
                        'dcc_iterations': iterations, 'function_iterations': 10}

    def encode(self, features):
        x = np.asarray(features, dtype=np.float64)
        if (self.weight is None or x.ndim != 2 or not len(x)
                or x.shape[1] != self.dimension or not np.isfinite(x).all()):
            raise ValueError('invalid encoder input or unfitted model')
        return np.packbits(x@self.weight >= 0, axis=1, bitorder='big')
