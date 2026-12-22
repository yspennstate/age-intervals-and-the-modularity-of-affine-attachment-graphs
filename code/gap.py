"""For every g = gamma in [0,1/2]: the best three intervals beat the best two.  Everything is divided by g:
 j2(c) = 2c q(2-g q)                                       two intervals [0,c],(c,1],   q = q(sqrt c)
 j3(x,y) = j2(y) + j2(x) + 2 sqrt(xy)[q_r - q_x - q_y + g q_x q_y],   q_r = q(sqrt(x/y))
 j2' = 2(q-h) + 2g q h,   c j2'' = 2-2h-q-k + g(qk-h^2-2q-2k) + 2g^2 qk,   k = (1-2g)q + 2(1-s).
For each g-box fixed x, y, c0 on the grid.  Near c0 (|s-s0| <= W) j2'' <= -mu, so j2(c) <= j2(c0) + j2'(c0)^2/(2 mu); far from c0 a crude bound.
j3 - j2(c0) is enclosed by a first-order model in g: q(s;g) is convex in g with 0 <= q_gg <= l^4/24, l = -2 ln s, so
q = chord - e with 0 <= e <= (width^2/8) l^4/24."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
def pt(x):                                   # a Decimal or Fraction as interval
    f = float(x); return IV(dn(f), up(f))
class TM:                                    # a0 + a1 tau + r, tau in [-1,1]
    def __init__(s, a0, a1=None, r=None): s.a, s.b, s.r = IV.of(a0), IV.of(0.0 if a1 is None else a1), IV.of(0.0 if r is None else r)
    def __add__(s, o):
        o = o if isinstance(o, TM) else TM(o); return TM(s.a+o.a, s.b+o.b, s.r+o.r)
    __radd__ = __add__
    def __neg__(s): return TM(-s.a, -s.b, -s.r)
    def __sub__(s, o): return s+(-(o if isinstance(o, TM) else TM(o)))
    def __rsub__(s, o): return TM(o)-s
    def __mul__(s, o):
        o = o if isinstance(o, TM) else TM(o); T = IV(-1.0, 1.0)
        return TM(s.a*o.a, s.a*o.b+s.b*o.a, s.b*o.b*IV(0.0, 1.0)+(s.a+s.b*T)*o.r+(o.a+o.b*T)*s.r+s.r*o.r)
    __rmul__ = __mul__
    def rng(s): return s.a+s.b*IV(-1.0, 1.0)+s.r
def fq(s, g):
    l = -2*np.log(s)
    if g < 1e-9: return l-2*(1-s)
    if abs(g-.5) < 1e-9: return 2-2*s-s*l
    return ((1-np.exp(-g*l))/g-2*(1-s))/(1-2*g)
def f2(j, g): s = j/S; q = fq(s, g); return 2*s*s*q*(2-g*q)
def f3(a, b, g):
    s, t = a/S, b/S; x, y = fq(s, g), fq(t, g)
    return f2(a, g)+f2(b, g)+2*s*t*(fq(a/b, g)-x-y+g*x*y)
def climb(f, p):
    v = f(*p)
    for st in (64, 16, 4, 1):
        go = True
        while go:
            go = False
            for i in range(len(p)):
                for d in (-st, st):
                    r = list(p); r[i] += d
                    u = f(*r)
                    if u > v: v, p, go = u, r, True
    return p
if __name__ == '__main__':
    T0 = time.time(); M = int(sys.argv[1]); T = grid(M); W = 250
    c0 = [1710]; p = [1630, 1785]; res = []
    for i in range(M):
        g0, g1 = T.gs[i], T.gs[i+1]; gm = float(g0+g1)/2
        c0 = climb(lambda a: f2(a, gm), c0); p = climb(lambda a, b: f3(a, b, gm), p)
        wd = up(float(g1-g0))
        def Q(num, den):
            fr = Fraction(num, den); a, b = pt(dq(fr, g0)), pt(dq(fr, g1)); l = pt(-2*(D(num)/D(den)).ln())
            return TM((a+b)*0.5, (b-a)*0.5, IV(-1.0, 0.0)*(IV(wd)*IV(wd)*l*l*l*l*pt(D(1)/D(192))))
        g = TM(pt((g0+g1)/2), pt((g1-g0)/2))
        def j2(j, q): s = IV(j/S); return 2.0*s*s*q*(2.0-g*q)
        a, b = p; c = c0[0]; qx, qy, qc, qr = Q(a, S), Q(b, S), Q(c, S), Q(a, b)
        j3 = j2(a, qx)+j2(b, qy)+2.0*IV(a/S)*IV(b/S)*(qr-qx-qy+g*qx*qy)
        hc = 2.0*(1.0-IV(c/S))-(1.0+2.0*g)*qc
        d1 = (2.0*(qc-hc)+2.0*g*qc*hc).rng()
        # concavity near c0, on cells of s
        J = np.arange(c-W, c+W); o = np.full(len(J), i); G = T.G(o, o+1); q = T.q(o, o+1, J, J+1); s = IV(J/S, (J+1)/S)
        h = 2.0*(1.0-s)-(1.0+2.0*G)*q; k = (1.0-2.0*G)*q+2.0*(1.0-s)
        cc = 2.0-2.0*h-q-k+G*(q*k-h*h-2.0*q-2.0*k)+2.0*G*G*q*k
        assert cc.hi.max() < 0
        mu = -up(cc.hi.max()/((J[-1]+1)/S)**2)*(1-1e-12)
        D3 = j3-j2(c, qc); low = (D3.rng()-d1*d1*IV(dn(0.5/mu), up(0.5/mu))).lo
        J = np.concatenate([np.arange(1, c-W), np.arange(c+W, S)]); o = np.full(len(J), i); G = T.G(o, o+1); q = T.q(o, o+1, J, J+1); s = IV(J/S, (J+1)/S)
        far = (2.0*s*s*q*(2.0-G*q)).hi
        # cell [0,1/S]: 0 <= 2c q (2-g q) = (2/g)(c - V^2) <= 4c q, and sqrt c q <= sqrt c l <= 2/e
        near0 = up(4*up(2/np.e)/S)
        fmarg = j3.rng().lo-max(far.max(), near0)
        res.append((float(low), float(fmarg), mu, a, b, c))
        if i % (M//8) == 0 or i == M-1: print('g in [%s,%s]: x=(%d/4096)^2 y=(%d/4096)^2 c0=(%d/4096)^2  j3-max j2 >= %.3e, far margin %.3f, mu %.2f' % (g0, g1, a, b, c, low, fmarg, mu), flush=True)
    r = np.array(res); print('boxes %d; min of the lower bounds of (J3 - max J2)/gamma: %.4e; min far margin %.4f; min mu %.3f; time %.0fs' % (M, r[:, 0].min(), r[:, 1].min(), r[:, 2].min(), time.time()-T0))
    print('three intervals beat two for all g in [0,1/2]:', bool(r[:, 0].min() > 0 and r[:, 1].min() > 0))
