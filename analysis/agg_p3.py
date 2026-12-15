"""Aggregate P3 (LLM explanations audited against exact counterfactuals).

Input: results/p3/<ds>_<model>_<llm>.jsonl, one record per (seed, user, condition).
Per dataset x model x LLM x condition, with the user as the unit (values first
averaged over seeds within a user):
  parse_ok      share of answers that parsed as the requested JSON
  halluc        share of cited items that are not in the user's profile
  prec          precision of the cited items against the exact top-K influential items
  in_exact_greedy       share of cited items that are in the exact counterfactual deletion set
  valid         deleting the cited items removes the target from the top-N (exact)
  rank_after    target rank after deleting the cited items
  support_rank  mean exact-influence rank of the cited items (1 = most influential)
  genre_wrong   share of answers that name a genre the target does not have
Baselines (same K): exact top-K, random K profile items, K most similar items.
Tests (Wilcoxon over users, Holm within dataset x model x LLM):
  grounded vs blind on prec, valid, halluc; LLM vs random and vs similar on prec
  valid and rank_after; LLM vs exact top-K on valid and rank_after; grounded vs the
  0.6 expected from copying any 3 of the 5 listed items on prec.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsbench.stats import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")


def prec(items, ref):
    return len(set(items) & set(ref)) / len(items) if items else np.nan


def load(tag="p3"):
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", tag, "*.jsonl"))):
        ds, model, llm = os.path.basename(f)[:-6].split("_", 2)
        for line in open(f):
            r = json.loads(line)
            nc = r.get("n_cited") or 0
            b = r.get("baselines", {})
            ref = r.get("exact_topK", [])
            row = {"dataset": ds, "model": model, "llm": llm, "seed": r["seed"], "user": r["user"],
                   "condition": r["condition"], "parse_ok": float(bool(r.get("parse_ok"))),
                   "n_cited": nc, "halluc": (r.get("n_halluc", 0) / nc) if nc else np.nan,
                   # denominator K; an answer without any matched item scores 0 and, since
                   # nothing is deleted, leaves the target at rank 0
                   "prec": r.get("prec_vs_exact", 0.0),
                   "in_top5": np.mean([x < 5 for x in r["cited_support_rank"]]) if r.get("cited") else np.nan,
                   "in_exact_greedy": r.get("in_exact_greedy", np.nan) if r.get("cited") else np.nan,
                   "valid": r.get("llm_valid", 0) if r.get("cited") else 0,
                   "rank_after": r.get("llm_rank_after", 0) if r.get("cited") else 0,
                   "support_rank": np.mean(r["cited_support_rank"]) if r.get("cited_support_rank") else np.nan,
                   "genre_wrong": float(len(r.get("genres_wrong_for_target") or []) > 0)
                   if r.get("genres_said") is not None else np.nan,
                   "target_head": r.get("target_head")}
            for bn in ("exact", "random", "similar"):
                if bn in b:
                    row[f"{bn}_valid"] = b[bn]["valid"]
                    row[f"{bn}_rank_after"] = b[bn]["rank_after"]
                    row[f"{bn}_prec"] = prec(b[bn]["items"], ref)
            rows.append(row)
    return pd.DataFrame(rows)


MET = ["parse_ok", "halluc", "prec", "in_top5", "in_exact_greedy", "valid", "rank_after", "support_rank", "genre_wrong",
       "exact_valid", "random_valid", "similar_valid", "random_prec", "similar_prec",
       "exact_rank_after", "random_rank_after", "similar_rank_after"]


def main(tag="p3"):
    os.makedirs(OUT, exist_ok=True)
    df = load(tag)
    df.to_csv(os.path.join(OUT, f"{tag}_raw.csv"), index=False)
    met = [m for m in MET if m in df.columns]
    U = df.groupby(["dataset", "model", "llm", "condition", "user"])[met].mean().reset_index()
    seeds = df.groupby(["dataset", "model", "llm", "condition"]).seed.nunique().rename("n_seeds")
    U.to_csv(os.path.join(OUT, f"{tag}_users.csv"), index=False)
    summ = U.groupby(["dataset", "model", "llm", "condition"])[met].agg(["mean", "sem"])
    summ[("n_seeds", "")] = seeds
    summ[("n_users", "")] = U.groupby(["dataset", "model", "llm", "condition"]).user.nunique()
    summ.to_csv(os.path.join(OUT, f"{tag}_summary.csv"))
    # seed-level spread: mean per seed, then std over seeds
    S = df.groupby(["dataset", "model", "llm", "condition", "seed"])[met].mean()
    S.groupby(level=[0, 1, 2, 3]).std().to_csv(os.path.join(OUT, f"{tag}_seed_std.csv"))
    tests = []
    for (ds, mdl, llm), d in U.groupby(["dataset", "model", "llm"]):
        recs = []
        piv = d.pivot_table(index="user", columns="condition", values=["prec", "valid", "halluc"])
        for m in ["prec", "valid", "halluc"]:
            if ("blind" in piv[m]) and ("grounded" in piv[m]):
                x = piv[m][["grounded", "blind"]].dropna()
                diff = x.grounded - x.blind
                p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                recs.append({"test": "grounded - blind", "metric": m, "n": len(x), "a": x.grounded.mean(),
                             "b": x.blind.mean(), "diff": diff.mean(), "p": p})
        for cond, dc in d.groupby("condition"):
            if cond == "grounded":  # copying any 3 of the 5 listed items gives precision 0.6 on average
                diff = dc.prec - 0.6
                recs.append({"test": "grounded: LLM - random 3 of the 5 listed", "metric": "prec", "n": len(diff),
                             "a": dc.prec.mean(), "b": 0.6, "diff": diff.mean(), "p": wilcoxon(diff).pvalue})
            for bn in ("random", "similar", "exact"):
                for m, bm in [("prec", f"{bn}_prec"), ("valid", f"{bn}_valid"), ("rank_after", f"{bn}_rank_after")]:
                    if bn == "exact" and m == "prec":
                        continue
                    if bm not in dc:
                        continue
                    x = dc[[m, bm]].dropna()
                    diff = x[m] - x[bm]
                    p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                    recs.append({"test": f"{cond}: LLM - {bn}", "metric": m, "n": len(x), "a": x[m].mean(),
                                 "b": x[bm].mean(), "diff": diff.mean(), "p": p})
        for r, ph in zip(recs, holm([r["p"] for r in recs])):
            tests.append({"dataset": ds, "model": mdl, "llm": llm, **r, "p_holm": ph})
    T = pd.DataFrame(tests)
    T.to_csv(os.path.join(OUT, f"{tag}_tests.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.xs("mean", axis=1, level=1).round(3).to_string())
    if len(T):
        print(T.round(4).to_string())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
