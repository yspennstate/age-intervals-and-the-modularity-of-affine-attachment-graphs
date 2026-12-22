"""Uniqueness of the best two cuts, row by row of g.  Boxes of pattern 012 that survive the necessary conditions of patterns.py and the second-order
test maxlike hold every maximiser.  On a convex polygon around them the Hessian of j3 = J3/g is negative definite, so it has one critical point at most.
Formulas (D = t d/dt, k = 2(1-s)+(1-2g)q):
 Dq = -(q+h)/2,  Dh = h/2-1+(1/2+g)k,  Dk = -(1-g k),  j3 = j2(x)+j2(y)-c(x,y),
 D_x c = sqrt(xy)[q_y-h_x+h_r+g q_y h_x],  D_y c = sqrt(xy)[q_x-h_y-k_r+g q_x h_y],  r = x/y."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
from patterns import solve

def forms(T, g0, g1, a, b, c, d):
    """A = x^2 j_xx, B = y^2 j_yy, C = x y j_xy on boxes a <= 4096 sqrt x <= b, c <= 4096 sqrt y <= d (points with x <= y)"""
    G = T.G(g0, g1)
    def fn(lo, hi):
        s = IV(lo/S, hi/S); q = T.q(g0, g1, lo, hi); u = 2.0*(1.0-s)
        return s, q, u-(1.0+2.0*G)*q, u+(1.0-2.0*G)*q
    sx, qx, hx, kx = fn(a, b); sy, qy, hy, ky = fn(c, d); sr, qr, hr, kr = fn(np.minimum(S, a*S//d), np.minimum(S, -(-b*S//c)))
    j2pp = lambda q, h, k: 2.0-2.0*h-q-k+G*(q*k-h*h-2.0*q-2.0*k)+2.0*G*G*q*k          # t j2''(t)
    Dh = lambda h, k: 0.5*h-1.0+(0.5+G)*k
    R = sx*sy; cx = qy-hx+hr+G*qy*hx; cy = qx-hy-kr+G*qx*hy
    A = sx*sx*j2pp(qx, hx, kx)-R*(-0.5*cx-Dh(hx, kx)*(1.0-G*qy)+Dh(hr, kr))
    B = sy*sy*j2pp(qy, hy, ky)-R*(-0.5*cy-Dh(hy, ky)*(1.0-G*qx)-(1.0-G*kr))
    C = -1.0*R*(0.5*cx-0.5*(qy+hy)*(1.0+G*hx)-Dh(hr, kr))
    return A, B, C

def hess(T, g0, g1, X, Y, step, boxes=None):
    """negative definite on the part x <= y of the rectangle X x Y (a convex set)?  upper bounds of A, B, C^2-AB over cells"""
    ex = np.unique(np.append(np.arange(X[0], X[1], step), X[1])); ey = np.unique(np.append(np.arange(Y[0], Y[1], step), Y[1]))
    a, c = [v.ravel() for v in np.meshgrid(ex[:-1], ey[:-1], indexing='ij')]; b, d = [v.ravel() for v in np.meshgrid(ex[1:], ey[1:], indexing='ij')]
    ok = a <= d
    if boxes is not None:      # keep the cells that meet the polygon {<e,(x,y)> <= max of <e,.> over the boxes, 64 directions e}: convex, holds all boxes
        (xl, yl), (xh, yh) = [(v/S)**2 for v in boxes]; A0, B0, C0, D0 = [(v/S)**2 for v in (a, b, c, d)]
        for th in np.arange(64)*np.pi/32:
            e, f = np.cos(th), np.sin(th); top = (np.maximum(e*xl, e*xh)+np.maximum(f*yl, f*yh)).max()
            ok &= np.minimum(e*A0, e*B0)+np.minimum(f*C0, f*D0) <= top+1e-12       # 1e-12 is far above the rounding error of these sums
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    A, B, C = forms(T, np.full(len(a), g0), np.full(len(a), g1), a, b, c, d)
    C2 = up(np.maximum(np.abs(C.lo), np.abs(C.hi))**2); neg = (A.hi < 0) & (B.hi < 0)
    return A.hi.max(), B.hi.max(), np.where(neg, up(C2-dn(A.hi*B.hi)), 9).max(), (A, B, C)

def maxlike(T, lo, hi, g0, g1):
    """False where a local maximum of j3 is impossible: j_xx > 0 or j_yy > 0 or det < 0 on the whole box"""
    A, B, C = forms(T, g0, g1, lo[0], hi[0], lo[1], hi[1])
    P = A*B; m = np.where((C.lo > 0) | (C.hi < 0), np.minimum(np.abs(C.lo), np.abs(C.hi)), 0.0)
    return ~((A.lo > 0) | (B.lo > 0) | (dn(m*m) > P.hi))

def clusters(left):
    lo = np.hstack([x[0] for x in left]); hi = np.hstack([x[1] for x in left]); o = np.argsort(lo[0]); lo, hi = lo[:, o], hi[:, o]
    top = np.maximum.accumulate(hi[0]); gap = lo[0][1:]-top[:-1]; i = int(gap.argmax())
    if gap[i] <= 0: return [(lo, hi)], 0
    return [(lo[:, :i+1], hi[:, :i+1]), (lo[:, i+1:], hi[:, i+1:])], int(gap[i])
if __name__ == '__main__':
    M = int(sys.argv[3]) if len(sys.argv) > 3 else 256; T = grid(M); T0 = time.time(); bad = []; w = [-9., -9., -9.]; i0, i1 = int(sys.argv[1]), int(sys.argv[2]); mxd = 9999
    for i in range(i0, i1):
        s, left, st, msg = solve(T, [0, 1, 2], (i, i+1), minw=1, tlim=30)
        lo = np.hstack([x[0] for x in left]); hi = np.hstack([x[1] for x in left]); g0 = np.full(lo.shape[1], i)
        k = maxlike(T, lo, hi, g0, g0+1); n0 = len(k); lo, hi = lo[:, k], hi[:, k]
        X, Y = (int(lo[0].min()), int(hi[0].max())), (int(lo[1].min()), int(hi[1].max())); r = hess(T, i, i+1, X, Y, 1, (lo, hi))[:3]
        good = msg == 'done' and max(r) < 0 and X[1] < Y[0]
        if not good: bad.append(i)
        else: w = [max(p, float(q)) for p, q in zip(w, r)]; mxd = min(mxd, Y[0]-X[1])
        if i % 16 == 0: print(i, msg, 'boxes %d, not saddle %d' % (n0, k.sum()), X, Y, [round(float(z), 4) for z in r], '%.0fs' % (time.time()-T0), flush=True)
    print('rows %d..%d of %d: unique critical point of maximum type except in rows %s; least y-x in s %d/4096' % (i0, i1, M, bad, mxd))
    print('worst upper bounds of A, B, C^2-AB in the good rows: %s, time %.0fs' % ([round(v, 5) for v in w], time.time()-T0))
