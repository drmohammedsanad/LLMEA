"""P3: what the LLMs cite when they are not faithful. For every answer, compares the
cited items with the user's whole history: rating, position in the prompt (the list is
sorted by rating), sharing a genre/category with the target. Also counts citations that
match nothing in the history and how many of those are the recommended item itself."""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.p3_llm_audit import canon  # noqa: E402
from rsbench.data import load_split  # noqa: E402


def gs(x):
    return {a.strip().lower() for a in re.split(r"[|,]", x) if a.strip()}


def main():
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "p3", "*.jsonl"))):
        ds = os.path.basename(f).split("_")[0]
        sp = load_split(ds, 0)
        csr = {}
        rs = [json.loads(x) for x in open(f)]
        for u in {r["user"] for r in rs}:
            m = sp.train[sp.train[:, 0] == u]
            o = np.argsort(m[:, 1], kind="stable")
            csr[u] = (m[o, 1].astype(int), m[o, 2])
        for cond in ("blind", "grounded"):
            A = []
            hal = tgt = tot = 0
            for r in rs:
                if r["condition"] != cond:
                    continue
                tot += r["n_cited"]; hal += r["n_halluc"]
                tn = canon(sp.item_titles.get(r["target"], ""))
                tgt += sum(canon(c) == tn for c in r.get("cited_titles", []))
                if not r["cited"]:
                    continue
                it, ra = csr[r["user"]]
                assert len(it) == r["n_items"]
                order = [int(a) for a, b in sorted(zip(it, ra), key=lambda x: -x[1])]
                rd = dict(zip(it.tolist(), ra))
                tg = gs(sp.item_genres.get(r["target"], ""))
                sh = lambda S: np.mean([bool(tg & gs(sp.item_genres.get(int(i), ""))) for i in S])
                jac = lambda S: np.mean([len(tg & gs(sp.item_genres.get(int(i), ""))) / max(1, len(tg | gs(sp.item_genres.get(int(i), "")))) for i in S])
                c = r["cited"]; top = r["exact_topK"]
                A.append([r["user"], np.mean([rd[i] for i in c]), ra.mean(), np.mean([rd[i] for i in top]),
                          np.mean([order.index(i) < 5 for i in c]), min(5, len(order)) / len(order),
                          np.mean([order.index(i) < 5 for i in top]), sh(c), sh(it), sh(top), jac(c), jac(it), jac(top)])
            A = np.array(A)
            us = np.unique(A[:, 0])
            M = np.mean([A[A[:, 0] == u, 1:].mean(0) for u in us], 0)
            print(f"{os.path.basename(f)[:-6]:24s} {cond:8s} cites={tot} unmatched={hal} target_itself={tgt} | rating cited {M[0]:.2f} all {M[1]:.2f} exact {M[2]:.2f}"
                  f" | first5 cited {M[3]:.2f} chance {M[4]:.2f} exact {M[5]:.2f} | shares genre cited {M[6]:.2f} all {M[7]:.2f} exact {M[8]:.2f}"
                  f" | jaccard cited {M[9]:.2f} all {M[10]:.2f} exact {M[11]:.2f}")
    # shared cases across the LLMs
    for ds in ("ml1m", "yelp"):
        r0 = [json.loads(x) for x in open(glob.glob(os.path.join(ROOT, "results", "p3", f"{ds}_*llama*"))[0])]
        b = [r for r in r0 if r["condition"] == "blind"]
        by = {}
        for r in b:
            by.setdefault(r["user"], set()).add(r["target"])
        print(ds, "users whose target is the same for all seeds %.3f" % np.mean([len(v) == 1 for v in by.values()]), "distinct targets", len({r["target"] for r in b}))


if __name__ == "__main__":
    main()
