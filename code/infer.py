"""Wild cluster score bootstrap (Kline & Santos 2012) with test-inversion CIs, and delete-one-cluster jackknife."""
import numpy as np
from core import OLogit


class ScoreBoot:
    def __init__(self, m, g, B=9999, seed=20240229):
        self.m = m; self.g = np.asarray(g)
        self.G = np.unique(self.g); self.nG = len(self.G)
        rng = np.random.default_rng(seed)
        self.W = rng.choice([-1.0, 1.0], size=(B, self.nG))
        self.idx = [np.where(self.g == c)[0] for c in self.G]
        self.full, self.ll = m.fit()
        self._start = self.full

    def _stat(self, par, j):
        """Score-based t statistic for coefficient j at (restricted) par, plus bootstrap draws."""
        m = self.m
        S = m.scores(par)
        Sg = np.array([S[ix].sum(0) for ix in self.idx])          # G x k
        Hi = np.linalg.inv(m.hessian(par))
        a = Hi[2 + j]                                               # row picking coefficient j
        u = Sg @ a                                                  # G cluster contributions to numerator
        num = u.sum()
        den = np.sqrt(((u - u.mean()) ** 2).sum() * self.nG / (self.nG - 1))
        t = num / den
        ub = self.W * u                                             # B x G
        numb = ub.sum(1)
        denb = np.sqrt(((ub - ub.mean(1, keepdims=True)) ** 2).sum(1) * self.nG / (self.nG - 1))
        tb = numb / denb
        return t, tb

    def pvalue(self, j, b0=0.0):
        par, _ = self.m.fit(fixed=(j, b0), start=self._start)
        t, tb = self._stat(par, j)
        return np.mean(np.abs(tb) >= np.abs(t)), t

    def ci(self, j, level=0.95, se=None):
        """Invert the bootstrap test: CI = {b0 : p(b0) > alpha}. Bisection on each side."""
        alpha = 1 - level
        bhat = self.full[2 + j]
        se = se if se is not None else 0.3
        f = lambda b0: self.pvalue(j, b0)[0] - alpha
        def side(sign):
            inner, outer = bhat, bhat + sign * 2 * se
            k = 0
            while f(outer) > 0 and k < 30:
                inner, outer = outer, outer + sign * 2 * se; k += 1
            for _ in range(30):
                mid = (inner + outer) / 2
                if f(mid) > 0: inner = mid
                else: outer = mid
                if abs(outer - inner) < 1e-4: break
            return (inner + outer) / 2
        return side(-1), side(+1)


def jackknife(X, y, g, start=None):
    G = np.unique(g); est = []
    for c in G:
        keep = g != c
        m = OLogit(X[keep], y[keep]); par, _ = m.fit(start=start)
        est.append(par[2:])
    est = np.array(est); nG = len(G)
    V = (nG - 1) / nG * ((est - est.mean(0)).T @ (est - est.mean(0)))
    return est, V
