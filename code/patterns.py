"""Label patterns: boxes of (s_1 <= .. <= s_{N-1}; g), s = sqrt t on the grid j/4096, g in rows of a table.  A box is dropped only if one
necessary condition for a maximiser fails on the whole box (outward rounding).  With m_i = sum of V, P(r) = r^(1/2+g), divided by g:
 E  at a cut i->j:  m_j - m_i + p_i - p_j >= 1 + phi(t)
 F  at a cut: psi_i = psi_j, where for 1_[0,x]:  psi^x(t)/g = r[-2(1-r)-(1-2g)q(r) - h(t) + q(x) + g q(x)h(t)],       r = sqrt(x/t),  x <= t
                                                psi^x(t)/g = (1/r)[h(r) - h(t) + q(x) + g q(x)h(t)],                  r = sqrt(t/x),  x >= t
 L  p_c(1) >= m_c for the last label c
 S  splitting a part of two intervals gives no gain: <1_I,(K-ww/2)1_L> >= 0
usage: patterns.py all M          the patterns 0101 0102 0121 0123, all g in [0,1/2]
       patterns.py one            pattern 012 (and the four above) for single values of g"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

def phi_h(T, G, g0, g1, a, b):
    """h on s in [a,b]/S, and a lower bound of phi there.  sup of h: at b if b <= s*, at a if a >= s*  (s* in [1/2, e^-1/2])"""
    rise, fall = b <= S//2, a >= int(0.6066*S)+1
    ta = np.where(rise, b, a); tb = np.where(fall, a, b)
    f2 = 1.0+2.0*G
    hu = (2.0*(1.0-IV(ta/S, tb/S))-f2*T.q(g0, g1, ta, tb)).hi
    la = np.where(rise, a, np.where(fall, b, a)); lb = np.where(rise, a, b)
    hl = (2.0*(1.0-IV(la/S, lb/S))-f2*T.q(g0, g1, la, lb)).lo
    ph = (-IV(hu)*(1.0+IV(G.hi)*IV(hu)*0.5)).lo
    return IV(np.minimum(hl, hu), hu), ph

def lin(co, X):
    r = IV(0.0)
    for c, x in zip(co, X):
        if c: r = r+float(c)*x
    return r

def test(T, lab, lo, hi, g0, g1, st):
    N = len(lab); K = max(lab)+1; M = lo.shape[1]; keep = np.ones(M, bool); G = T.G(g0, g1)
    co = np.zeros((K, N+1), int)
    for n in range(N): co[lab[n], n+1] += 1; co[lab[n], n] -= 1
    L = [np.zeros(M, int)]+list(lo)+[np.full(M, S)]; H = [np.zeros(M, int)]+list(hi)+[np.full(M, S)]
    V = [IV(0.0)]+[T.v(g0, g1, L[l], H[l]) for l in range(1, N)]+[IV(1.0)]
    Q = [None]+[T.q(g0, g1, L[l], H[l]) for l in range(1, N)]+[IV(0.0)]
    m = [lin(co[i], V) for i in range(K)]
    def cut(ok, name):
        nonlocal keep
        st[name] = st.get(name, 0)+int((keep & ~ok).sum()); keep = keep & ok
    hs = {}
    ratio = {}
    def rt(x, t):            # index bounds of sqrt(x/t), x <= t (positions in the list of cuts)
        if (x, t) not in ratio:
            ratio[x, t] = (np.minimum(S, L[x]*S//np.maximum(H[t], 1)), np.minimum(S, -(-H[x]*S//np.maximum(L[t], 1))))
            z = L[t] == 0; ratio[x, t][1][z] = S; ratio[x, t][0][H[t] == 0] = 0
        return ratio[x, t]
    for n in range(1, N):
        i, j = lab[n-1], lab[n]
        hs[n] = phi_h(T, G, g0, g1, L[n], H[n])
        c1 = np.zeros(n+1, int)
        for l in range(n):
            s = (lab[l] == i)*1-(lab[l] == j)*1
            c1[l+1] += s; c1[l] -= s
        P = [IV(0.0)]+[T.p(g0, g1, *rt(l, n)) for l in range(1, n)]+[IV(1.0)]
        cut((lin(co[j]-co[i], V)+lin(c1, P)).hi >= dn(1.0+hs[n][1]), 'E')
    c = lab[-1]
    cut((lin(co[c], [IV(0.0)]+[T.p(g0, g1, L[l], H[l]) for l in range(1, N)]+[IV(1.0)])-m[c]).hi >= 0, 'L')
    def cc(x, y):            # c(x,y) for cut positions x <= y
        if x == 0 or y == N: return IV(0.0)
        sx, sy = IV(L[x]/S, H[x]/S), IV(L[y]/S, H[y]/S)
        if x == y: return 2.0*sx*sx*Q[x]*(2.0-G*Q[x])
        return 2.0*sx*sy*(Q[x]+Q[y]-T.q(g0, g1, *rt(x, y))-G*Q[x]*Q[y])
    for i in range(K):
        w = [n for n in range(N) if lab[n] == i]
        if len(w) == 2:
            a, b = w            # intervals (a,a+1], (b,b+1] in positions
            cut((cc(a+1, b+1)-cc(a, b+1)-cc(a+1, b)+cc(a, b)).hi >= 0, 'S')
    for n in range(1, N):
        i, j = lab[n-1], lab[n]; d = co[i]-co[j]; h = hs[n][0]; tot = IV(0.0)
        for l in range(1, N):
            if not d[l]: continue
            tail = Q[l]-h+G*Q[l]*h
            if l == n: t = tail
            elif l < n:
                a, b = rt(l, n); r = IV(a/S, b/S)
                t = r*(tail-2.0*(1.0-r)-(1.0-2.0*G)*T.q(g0, g1, a, b))
            else:
                a, b = rt(n, l); r = IV(a/S, b/S)
                q = T.q(g0, g1, a, b); hr = 2.0*(1.0-r)-(1.0+2.0*G)*q
                t = IV(1.0+0*a, 1.0+0*a); inv = IV(dn(S/np.maximum(b, 1)), np.where(a > 0, up(S/np.maximum(a, 1)), np.inf))
                t = inv*(hr+tail)
            tot = tot+float(d[l])*t
        cut((tot.lo <= 0) & (tot.hi >= 0), 'F')
    return keep

def solve(T, lab, grange, minw=8, tlim=55, chunk=6000, wg=1.0):
    """returns (boxes tested, left-over boxes, statistics, message)"""
    d = len(lab)-1; nr = len(T.gs)-1
    st = [(np.zeros((d, 1), int), np.full((d, 1), S), np.array([grange[0]]), np.array([grange[1]]))]
    left = []; seen = 0; stat = {}; t0 = time.time()
    while st:
        lo, hi, g0, g1 = st.pop()
        if lo.shape[1] > chunk:
            st.append((lo[:, chunk:], hi[:, chunk:], g0[chunk:], g1[chunk:])); lo, hi, g0, g1 = lo[:, :chunk], hi[:, :chunk], g0[:chunk], g1[:chunk]
        for l in range(1, d): lo[l] = np.maximum(lo[l], lo[l-1])
        for l in range(d-2, -1, -1): hi[l] = np.minimum(hi[l], hi[l+1])
        ok = (lo <= hi).all(axis=0)
        lo, hi, g0, g1 = lo[:, ok], hi[:, ok], g0[ok], g1[ok]
        if not len(g0): continue
        seen += len(g0)
        k = test(T, lab, lo, hi, g0, g1, stat); lo, hi, g0, g1 = lo[:, k], hi[:, k], g0[k], g1[k]
        if not len(g0): continue
        wd = np.vstack([(hi-lo)/S, np.where(g1-g0 > 1, (g1-g0)/max(nr, 1)*0.5*wg, 0)])
        small = ((hi-lo) <= minw).all(axis=0) & (g1-g0 <= 1)
        if small.any():
            left.append((lo[:, small], hi[:, small], g0[small], g1[small]))
            lo, hi, g0, g1, wd = lo[:, ~small], hi[:, ~small], g0[~small], g1[~small], wd[:, ~small]
            if sum(len(x[2]) for x in left) > 300000: return seen, left, stat, 'TOO MANY LEFT'
        if not len(g0): continue
        wd[:d][(hi-lo) <= 1] = 0
        ax = wd.argmax(axis=0); ix = np.arange(len(g0)); A = np.vstack([lo, g0]); B = np.vstack([hi, g1])
        mid = (A[ax, ix]+B[ax, ix])//2
        A2, B2 = A.copy(), B.copy(); B2[ax, ix] = mid; A3, B3 = A.copy(), B.copy(); A3[ax, ix] = mid
        A = np.hstack([A2, A3]); B = np.hstack([B2, B3])
        st.append((A[:d], B[:d], A[d], B[d]))
        if time.time()-t0 > tlim: return seen, left, stat, 'TIME (stack %d)' % sum(len(x[2]) for x in st)
    return seen, left, stat, 'done'

def report(T, lab, gr, **kw):
    t0 = time.time(); s, left, stat, msg = solve(T, lab, gr, **kw); k = sum(len(x[2]) for x in left)
    line = '%s %s: boxes %d, left %d, %s, %.0fs' % (''.join(map(str, lab)), msg, s, k, stat, time.time()-t0)
    hull = None
    if k:
        hull = [(min(x[0][l].min() for x in left), max(x[1][l].max() for x in left)) for l in range(len(lab)-1)]
        line += ' hull s*4096 %s, g rows %d..%d' % ([(int(a), int(b)) for a, b in hull], min(x[2].min() for x in left), max(x[3].max() for x in left))
    print(line, flush=True)
    return hull, msg
FOUR = [[0, 1, 0, 1], [0, 1, 0, 2], [0, 1, 2, 1], [0, 1, 2, 3]]
if __name__ == '__main__':
    if sys.argv[1] == 'all':
        M = int(sys.argv[2]); T = grid(M); print('all g in [0,1/2], %d rows' % M)
        bad = [lab for lab in FOUR if report(T, lab, (0, M), minw=4) != (None, 'done')]
        if bad: sys.exit('FAILED: %s' % bad)
        print('EXCLUDED: all four patterns, every g in [0,1/2]')
    else:
        F = Fraction
        for nm, g in (('inf', F(1, 2)), ('8', F(2, 5)), ('4', F(1, 3)), ('2', F(1, 4)), ('1', F(1, 6)), ('1/2', F(1, 10)), ('1/4', F(1, 18)), ('1/8', F(1, 34))):
            T = Tab([g]); print('delta', nm, 'gamma', g)
            report(T, [0, 1, 2], (0, 0), minw=3)
