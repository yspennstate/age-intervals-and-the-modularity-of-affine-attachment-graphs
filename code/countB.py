"""Number of changes: a lower bound, with outward rounding, of
  S_n = min over 0 < t_1 <= .. <= t_n <= t_{n+1} = 1 and g in [0,1/2] of  V(t_1) + sum_i [ phi(t_i) + (t_i/t_{i+1})^(1/2+g) ],
  phi = -h(1+g h/2),  h = 2(1-s) - (1+2g) q(s),  s = sqrt t.
If S_4 > 1 and C_5 >= C_4 on every cell then S_n > 1 for all n >= 4, so there are at most three changes.
phi decreases in h and in g; for fixed g, h (that is sqrt f) rises in s up to s* and falls after it, s*^2 = (1-b)^(1/b) in [1/4, 1/e]."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
T0 = time.time(); M = int(sys.argv[1]); T = grid(M)
idx = [0]
while idx[-1] < S: idx.append(min(S, idx[-1]+max(1, int(idx[-1]*0.004), 20 if idx[-1] < 60 else 0)))
idx = np.array(idx); a, b = idx[:-1], idx[1:]; n = len(a)
rat = np.minimum(S, a[:, None]*S//b[None, :]); LOW = np.tril_indices(n, -1)
rise, fall = b <= S//2, a >= int(0.6066*S)+1        # e^(-1/2) = 0.60653..
ta = np.where(rise, b, a); tb = np.where(fall, a, b)  # the s-values where h can be largest
worst = [9.]*5; inc = 9.; at = 0
for i in range(M):
    g0 = np.full(n, i); g1 = g0+1; G = T.G(g0, g1)
    h = 2.0*(1.0-IV(ta/S, tb/S))-(1.0+2.0*G)*T.q(g0, g1, ta, tb)
    hu = h.hi
    phi = (-IV(hu)*(1.0+IV(G.hi)*IV(hu)*0.5)).lo
    V = T.v(g0, g1, a, a).lo
    R = np.maximum(dn(dn(T.P[i+1][rat])), 0); R[LOW] = np.inf
    C = dn(phi+np.maximum(dn(dn(T.P[i+1][a])), 0)); out = [dn(C+V).min()]
    for k in range(4):
        Cp = C; C = dn(phi+dn(R+C[None, :]).min(axis=1)); out.append(dn(C+V).min())
    if out[3] < worst[3]: at = i
    worst = [min(x, y) for x, y in zip(worst, out)]; inc = min(inc, dn(C-Cp).min())
print('cells of s: %d, boxes of g: %d (all of [0,1/2])' % (n, M))
print('lower bounds of S_1..S_5:', [float('%.5f' % (x-5e-6)) for x in worst], ' worst S_4 at g box', at)
print('min over cells of C_5 - C_4: %.4f   time %.0fs' % (inc, time.time()-T0))
print('S_4 > 1 and C_5 >= C_4:', worst[3] > 1 and inc >= 0)
