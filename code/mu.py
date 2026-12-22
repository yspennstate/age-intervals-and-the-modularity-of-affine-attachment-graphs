"""Enclosure of mu_delta and of the two cuts for single values of delta, given that a maximiser has exactly the pattern 012:
1. boxes (patterns.solve) and the second-order test uniq.maxlike leave boxes that hold every maximiser (sqrt x, sqrt y);
2. on a convex polygon Q around them the Hessian of J3 is negative definite (cells, outward rounding), so Q has at most one critical point;
3. p = numerical critical point (45 digits); on the square R of half side r = 1e-4 around p the Hessian is <= -lam < 0 and |grad(p)| < lam r, so R has a
   critical point p*, |p* - p| <= |grad|/lam, J3(p) <= J3(p*) <= J3(p) + |grad|^2/(2 lam);  R lies in Q, so p* is the only maximiser."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
from patterns import solve
from uniq import maxlike, hess as hq
def pw(x, a): return (a*x.ln()).exp()
class Fn:
    def __init__(s, b): s.b = b
    def V(s, t): return t-t*t.ln()/2 if s.b == 0 else (pw(t, 1-s.b)-(1-2*s.b)*t)/(2*s.b)
    def w(s, t): return 1-t.ln() if s.b == 0 else ((1-s.b)*pw(t, -s.b)-(1-2*s.b))/s.b
    def J(s, x, y):
        b = s.b; Vx, Vy = s.V(x), s.V(y)
        A = 1-x*(y/x).ln()+y*y.ln() if b == 0 else 1+(x+y-pw(x, 1-b)*pw(y, b)-pw(y, 1-b))/b
        return A-Vx**2-(Vy-Vx)**2-(1-Vy)**2
    def grad(s, x, y):
        b = s.b; Vx, Vy = s.V(x), s.V(y)
        if b == 0: a, c = 1-(y/x).ln(), 1-x/y+y.ln()
        else: a, c = (1-(1-b)*pw(y/x, b))/b, 1/b-pw(x/y, 1-b)-(1-b)*pw(y, -b)/b
        return a+s.w(x)*(Vy-2*Vx), c+s.w(y)*(1-2*Vy+Vx)
    def hess(s, x, y):
        b = s.b; Vx, Vy = s.V(x), s.V(y); vv = lambda t: (1-b)*pw(t, -b-1)/2
        return (
            (1-b)*pw(x, -b-1)*pw(y, b)-s.w(x)**2+(4*Vx-2*Vy)*vv(x),
            (1-b)*(pw(x, 1-b)*pw(y, b-2)+pw(y, -b-1))-s.w(y)**2-(2-4*Vy+2*Vx)*vv(y),
            -(1-b)*pw(x, -b)*pw(y, b-1)+s.w(x)*s.w(y)/2)
def iv(f, a, b, sign):      # a monotone Decimal function on cells [a_i,b_i]
    fa = np.array([float(f(x)) for x in a]); fb = np.array([float(f(x)) for x in b])
    return IV(dn(fa), up(fb)) if sign > 0 else IV(dn(fb), up(fa))
def lam(F, X, Y, m=24):
    b = F.b; xs = [X[0]+(X[1]-X[0])*i/m for i in range(m+1)]; ys = [Y[0]+(Y[1]-Y[0])*i/m for i in range(m+1)]
    def side(p):
        a, c = p[:-1], p[1:]
        return dict(V=iv(F.V, a, c, 1), w=iv(F.w, a, c, -1), vv=iv(lambda t: (1-b)*pw(t, -b-1)/2, a, c, -1), mb=iv(lambda t: pw(t, -b), a, c, -1) if b else IV(np.ones(m)),
                    pb=iv(lambda t: pw(t, b), a, c, 1) if b else IV(np.ones(m)), inv=iv(lambda t: 1/t, a, c, -1), one=iv(lambda t: pw(t, 1-b), a, c, 1))
    x, y = side(xs), side(ys)
    ex = lambda q: IV(q.lo[:, None]*np.ones((1, m)), q.hi[:, None]*np.ones((1, m))); ey = lambda q: IV(q.lo[None, :]*np.ones((m, 1)), q.hi[None, :]*np.ones((m, 1)))
    x = {k: ex(v) for k, v in x.items()}; y = {k: ey(v) for k, v in y.items()}; f = float(1-b); f1 = IV(dn(f), up(f))
    xx = f1*x['mb']*x['inv']*y['pb']-x['w']*x['w']+(4.0*x['V']-2.0*y['V'])*x['vv']
    yy = f1*(x['one']*y['pb']*y['inv']*y['inv']+y['mb']*y['inv'])-y['w']*y['w']-(2.0-4.0*y['V']+2.0*x['V'])*y['vv']
    xy = x['w']*y['w']*0.5-f1*x['mb']*y['pb']*y['inv']
    axy = np.maximum(np.abs(xy.lo), np.abs(xy.hi))
    return -max(up(xx.hi+axy).max(), up(yy.hi+axy).max()), xx.hi.max(), yy.hi.max(), axy.max()
def newton(F, x, y):
    for _ in range(40):
        gx, gy = F.grad(x, y); a, c, e = F.hess(x, y); d = a*c-e*e
        sx, sy = (gx*c-gy*e)/d, (gy*a-gx*e)/d; x -= sx; y -= sy
        if abs(sx)+abs(sy) < D(10)**-36: break
    return x, y
if __name__ == '__main__':
    for nm, g in (('inf', Fraction(1, 2)), ('8', Fraction(2, 5)), ('4', Fraction(1, 3)), ('2', Fraction(1, 4)), ('1', Fraction(1, 6)), ('1/2', Fraction(1, 10)), ('1/4', Fraction(1, 18))):
        b = Fraction(1, 2)-g; F = Fn(D(b.numerator)/D(b.denominator)); T = Tab([g])
        n, left, st, msg = solve(T, [0, 1, 2], (0, 0), minw=1, tlim=50)
        lo = np.hstack([v[0] for v in left]); hi = np.hstack([v[1] for v in left]); z = np.zeros(lo.shape[1], int); k = maxlike(T, lo, hi, z, z); lo, hi = lo[:, k], hi[:, k]
        X, Y = [(int(lo[l].min()), int(hi[l].max())) for l in (0, 1)]; r = [float(v) for v in hq(T, 0, 0, X, Y, 1, (lo, hi))[:3]]
        print('delta %s: boxes %d %s, left %d, after the second-order test %d, hull s*4096 %s %s; on Q: A, B, C^2-AB <= %.4f %.4f %.5f' % (nm, n, msg, len(k), k.sum(), X, Y, *r), flush=True)
        x, y = newton(F, D('0.1545'), D(repr(((Y[0]+Y[1])/2/S)**2))); e = D('0.0001'); L, *hh = lam(F, (x-e, x+e), (y-e, y+e), 4)
        gx, gy = F.grad(x, y); n = (gx*gx+gy*gy).sqrt()+D(10)**-36; inQ = True; fx, fy = float(x), float(y)
        for th in np.arange(64)*np.pi/32:
            c, f = np.cos(th), np.sin(th); top = (np.maximum(c*lo[0]**2, c*hi[0]**2)+np.maximum(f*lo[1]**2, f*hi[1]**2)).max()/S**2
            inQ &= bool(c*fx+f*fy+0.0001*(abs(c)+abs(f)) < top-1e-12)
        ok = msg == 'done' and max(r) < 0 and L > 0 and n/D(float(L)) < e and inQ
        print('   %s: lam >= %.4f on R, R in Q: %s, |p*-p| <= %.0e, J3(p*)-J3(p) <= %.0e' % ('PASS' if ok else 'NOT PROVED', L, inQ, n/D(float(L)), n*n/2/D(float(L))+D(10)**-35))
        print('   mu = %s  x = %s  y = %s' % (str(F.J(x, y))[:32], str(x)[:30], str(y)[:30]), flush=True)
