"""Exact interaction-level counterfactual explanations for ALS models.

An explanation for (u, t) is a set S of u's training interactions whose deletion
pushes t out of u's top-N list, where the counterfactual user vector is the
model's own ridge fold-in on the reduced profile (exact, via Sherman-Morrison
downdates of the inverse, with the item factors fixed).

`check_removal` re-solves a user under another model after deleting a given set S,
which tests whether an explanation computed on one model still holds on another.
"""
import numpy as np


class FoldInState:
    def __init__(self, model, items, ratings):
        self.model = model
        self.off = model.off
        A, rhs, X, w, beta = model.foldin_system(items, ratings)
        self.H = np.linalg.inv(A)
        self.theta = self.H @ rhs
        self.items = list(map(int, items))
        self.X = {int(i): X[n] for n, i in enumerate(items)}
        self.w = {int(i): float(w[n]) for n, i in enumerate(items)}
        self.b = {int(i): float(beta[n]) for n, i in enumerate(items)}

    @property
    def p(self):
        return self.theta[self.off:]

    def _batch(self, cand):
        Xc = np.stack([self.X[j] for j in cand])
        w = np.array([self.w[j] for j in cand])
        b = np.array([self.b[j] for j in cand])
        G = Xc @ self.H
        h = np.einsum("ij,ij->i", G, Xc)
        xt = Xc @ self.theta
        return G, h, xt, w, b

    def loo_thetas(self, cand):
        G, h, xt, w, b = self._batch(cand)
        coef = -b + w * (xt - b * h) / (1 - w * h)
        return self.theta[None, :] + G * coef[:, None]

    def first_order_deltas(self, cand):
        G, h, xt, w, b = self._batch(cand)
        return G * (-b + w * xt)[:, None]

    def remove(self, j):
        x = self.X[j]
        w, b = self.w[j], self.b[j]
        g = self.H @ x
        h = x @ g
        self.theta = self.theta - b * g + w * g * (x @ self.theta - b * h) / (1 - w * h)
        self.H = self.H + w * np.outer(g, g) / (1 - w * h)
        self.items.remove(j)


def _scores_excl(model, p, seen, bi=None):
    s = model.rank_scores(p)
    s[seen] = -np.inf
    return s


def rank_of(model, p, seen, t):
    s = _scores_excl(model, p, seen)
    return int(np.sum(s > s[t]))


def _valid(model, p, seen, t, N):
    return rank_of(model, p, seen, t) >= N


def _gap(model, P_batch, t, pool, N, bi):
    S = P_batch @ model.Q[pool].T + bi[pool]
    st = P_batch @ model.Q[t] + bi[t]
    nth = -np.partition(-S, N - 1, axis=1)[:, N - 1]
    return st - nth


def _pool(model, p, seen, t, size=300):
    s = _scores_excl(model, p, seen)
    s[t] = -np.inf
    size = min(size, int(np.isfinite(s).sum()))
    return np.argpartition(-s, size - 1)[:size]


def explain(model, items, ratings, t, N, method="exact_greedy", budget=20, rng=None, min_keep=1):
    """Return dict(removed, valid). Methods: exact_greedy (adaptive exact greedy),
    influence (one-shot exact LOO ranking), first_order (FIA/ACCENT style,
    validity re-checked exactly), similarity, random."""
    bi = model.bi
    st = FoldInState(model, items, ratings)
    seen = list(map(int, items))
    max_steps = min(budget, len(st.items) - min_keep)
    if _valid(model, st.p, seen, t, N):
        return {"removed": [], "valid": True}
    order = None
    cand = list(st.items)
    if method == "random":
        order = [int(x) for x in rng.permutation(cand)]
    elif method == "similarity":
        Qn = model.Q / np.maximum(np.linalg.norm(model.Q, axis=1, keepdims=True), 1e-12)
        order = [cand[i] for i in np.argsort(-(Qn[cand] @ Qn[t]))]
    elif method == "influence":
        pool = _pool(model, st.p, seen, t)
        gap = _gap(model, st.loo_thetas(cand)[:, st.off:], t, pool, N, bi)
        order = [cand[i] for i in np.argsort(gap)]
    elif method == "first_order":
        D = st.first_order_deltas(cand)
        pool = _pool(model, st.p, seen, t)
        gap = _gap(model, (st.theta[None, :] + D)[:, st.off:], t, pool, N, bi)
        est = st.theta.copy()
        removed = []
        for a in np.argsort(gap)[:max_steps]:
            est = est + D[a]
            removed.append(int(cand[a]))
            if _valid(model, est[st.off:], seen, t, N):
                break
        for j in removed:
            st.remove(j)
        return {"removed": removed, "valid": bool(_valid(model, st.p, seen, t, N))}
    removed = []
    for step in range(max_steps):
        if order is not None:
            j = int(order[step])
        else:
            cand = list(st.items)
            pool = _pool(model, st.p, seen, t)
            gap = _gap(model, st.loo_thetas(cand)[:, st.off:], t, pool, N, bi)
            j = int(cand[int(np.argmin(gap))])
        st.remove(j)
        removed.append(j)
        if _valid(model, st.p, seen, t, N):
            return {"removed": removed, "valid": True}
    return {"removed": removed, "valid": False}


def explain_robust(models, items, ratings, t, N, budget=20, min_keep=1, agg="max"):
    """Multi-model exact greedy: pick the deletion that most reduces the worst
    (agg='max') or mean (agg='mean') margin of t over the ensemble, and stop
    once t is out of the top-N in every model of the ensemble."""
    sts = [FoldInState(m, items, ratings) for m in models]
    bis = [m.bi for m in models]
    seen = list(map(int, items))
    max_steps = min(budget, len(items) - min_keep)
    removed = []

    def all_valid():
        return all(_valid(m, s.p, seen, t, N) for m, s in zip(models, sts))

    if all_valid():
        return {"removed": [], "valid": True}
    for _ in range(max_steps):
        cand = list(sts[0].items)
        G = []
        for m, s, bi in zip(models, sts, bis):
            pool = _pool(m, s.p, seen, t)
            G.append(_gap(m, s.loo_thetas(cand)[:, s.off:], t, pool, N, bi))
        G = np.stack(G)
        score = G.max(0) if agg == "max" else G.mean(0)
        j = int(cand[int(np.argmin(score))])
        for s in sts:
            s.remove(j)
        removed.append(j)
        if all_valid():
            return {"removed": removed, "valid": True}
    return {"removed": removed, "valid": False}


def check_removal(model, items, ratings, removed, t, N):
    """Exact rank of t for this model after deleting `removed` from the profile.
    Returns (valid, rank_before, rank_after)."""
    items = np.asarray(items)
    ratings = np.asarray(ratings, float)
    seen = list(map(int, items))
    A, rhs, _, _, _ = model.foldin_system(items, ratings)
    th = np.linalg.solve(A, rhs)
    r0 = rank_of(model, th[model.off:], seen, t)
    keep = ~np.isin(items, np.asarray(removed, dtype=items.dtype))
    A, rhs, _, _, _ = model.foldin_system(items[keep], ratings[keep])
    th = np.linalg.solve(A, rhs)
    r1 = rank_of(model, th[model.off:], seen, t)
    return r1 >= N, r0, r1
