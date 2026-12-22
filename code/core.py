"""Interval arithmetic with outward rounding on numpy arrays, and tables of
   q(s; g) = [ (1-s^(2g))/g - 2(1-s) ] / (1-2g),   s = sqrt r in [0,1],  0 <= g <= 1/2
(g = 0: -2 ln s - 2(1-s);  g = 1/2: 2 - 2s + 2 s ln s).  q decreases in s and in g.
What is relied on: + - * / of IEEE doubles are correctly rounded (every result is widened by one unit in the last place on each side),
and ln, exp of Python's decimal module are correctly rounded (documented); tables use 45 digits and are widened by two units."""
import numpy as np
from decimal import Decimal as D, getcontext
from fractions import Fraction
getcontext().prec = 45
S = 4096                     # grid of s
dn = lambda x: np.nextafter(x, -np.inf)
up = lambda x: np.nextafter(x, np.inf)

class IV:
    __slots__ = ('lo', 'hi')
    def __init__(s, lo, hi=None):
        s.lo = np.asarray(lo, float); s.hi = s.lo if hi is None else np.asarray(hi, float)
    @staticmethod
    def of(x): return x if isinstance(x, IV) else IV(float(x))
    def __add__(s, o):
        if hasattr(o, 'r'): return NotImplemented      # Taylor models of gap.py
        o = IV.of(o); return _fix(dn(s.lo+o.lo), up(s.hi+o.hi))
    __radd__ = __add__
    def __neg__(s): return IV(-s.hi, -s.lo)
    def __sub__(s, o):
        if hasattr(o, 'r'): return NotImplemented
        o = IV.of(o); return _fix(dn(s.lo-o.hi), up(s.hi-o.lo))
    def __rsub__(s, o): return IV.of(o)-s
    def __mul__(s, o):
        if hasattr(o, 'r'): return NotImplemented      # Taylor models of gap.py
        o = IV.of(o)
        p = [s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi]
        return _fix(dn(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))), up(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3]))))
    __rmul__ = __mul__
def _fix(lo, hi):            # an undefined operation (0*inf, inf-inf) gives the whole line
    return IV(np.where(np.isnan(lo), -np.inf, lo), np.where(np.isnan(hi), np.inf, hi))
np.seterr(all='ignore')

def dq(sfrac, g):
    """q as a Decimal, s and g Fractions, 0 < s <= 1"""
    s = D(sfrac.numerator)/D(sfrac.denominator); l = s.ln()
    if g == 0: return -2*l-2*(1-s)
    if g == Fraction(1, 2): return 2-2*s+2*s*l
    G = D(g.numerator)/D(g.denominator)
    return ((1-(2*G*l).exp())/G-2*(1-s))/(1-2*G)

def tables(gs):
    """rows for the Fractions gs: Q (q), P (s^(1+2g)), V (s(1-g q)), nearest doubles"""
    n = len(gs); Q = np.empty((n, S+1)); P = np.empty((n, S+1)); V = np.empty((n, S+1))
    ss = [D(j)/S for j in range(S+1)]; ln = [None]+[x.ln() for x in ss[1:]]
    for a, g in enumerate(gs):
        G = D(g.numerator)/D(g.denominator)
        Q[a, 0] = np.inf if g == 0 else float(1/G); P[a, 0] = V[a, 0] = 0
        for j in range(1, S+1):
            s = ss[j]
            if g == 0: E = D(1); q = -2*ln[j]-2*(1-s)
            else:
                E = (2*G*ln[j]).exp()
                q = 2-2*s+2*s*ln[j] if 2*g == 1 else ((1-E)/G-2*(1-s))/(1-2*G)
            Q[a, j] = q; P[a, j] = s*E; V[a, j] = s*(1-G*q)
    return Q, P, V

class Tab:
    def __init__(t, gs, Q=None, P=None, V=None):
        t.gs = gs
        if Q is None: Q, P, V = tables(gs)
        t.Q, t.P, t.V = Q, P, V
        t.g = np.array([float(g) for g in gs])
    def G(t, g0, g1): return IV(np.maximum(dn(t.g[g0]), 0), np.minimum(up(t.g[g1]), 0.5))
    # j0 <= j1 index bounds of s, g0 <= g1 row bounds
    def q(t, g0, g1, j0, j1): return IV(np.maximum(dn(dn(t.Q[g1, j1])), 0), up(up(t.Q[g0, j0])))
    def p(t, g0, g1, j0, j1): return IV(np.maximum(dn(dn(t.P[g1, j0])), 0), np.minimum(up(up(t.P[g0, j1])), 1))
    def v(t, g0, g1, j0, j1): return IV(np.maximum(dn(dn(t.V[g1, j0])), 0), np.minimum(up(up(t.V[g0, j1])), 1))

def grid(M):
    """g = i/(2M), i = 0..M, cached beside this file"""
    import os, hashlib
    src = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tab%d.npz' % M)
    gs = [Fraction(i, 2*M) for i in range(M+1)]
    if os.path.exists(fn):
        # a stored table is used only if it was built by this version of the file
        z = np.load(fn)
        if str(z['src']) == src: return Tab(gs, z['Q'], z['P'], z['V'])
    t = Tab(gs); np.savez(fn, Q=t.Q, P=t.P, V=t.V, src=src); return t
if __name__ == '__main__':
    import sys, time
    t0 = time.time(); t = grid(int(sys.argv[1])); print('table', t.Q.shape, '%.0fs' % (time.time()-t0), t.Q[0, :3], t.V[-1, -3:])
