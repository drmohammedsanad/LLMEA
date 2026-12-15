"""P3 checks behind the statements in the text: run-to-run repeatability, how often the
answers stay inside the list given in the grounded prompt, what the unmatched citations
are, citations per answer, and the exact explainer's own coverage."""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.p3_llm_audit import canon, norm  # noqa: E402
from rsbench.data import load_split  # noqa: E402


def read(p):
    return [json.loads(x) for x in open(p)]


def main():
    R = os.path.join(ROOT, "results")
    print("== repeatability of the two MovieLens runs (same prompt, seed, temperature 0)")
    for f in sorted(glob.glob(os.path.join(R, "p3", "archive_oldmatcher", "*.jsonl"))):
        o = {(r["seed"], r["user"], r["condition"]): r for r in read(f)}
        n = read(os.path.join(R, "p3", os.path.basename(f)))
        c = [(o[k], r) for r in n if (k := (r["seed"], r["user"], r["condition"])) in o]
        print(os.path.basename(f), len(c), "same text %.3f" % np.mean([a["text"] == b["text"] for a, b in c]),
              "same target %.3f" % np.mean([a["target"] == b["target"] for a, b in c]),
              "same n_cited %.3f" % np.mean([a["n_cited"] == b["n_cited"] for a, b in c]))
    sp = {d: load_split(d, 0) for d in ("ml1m", "yelp")}
    for f in sorted(glob.glob(os.path.join(R, "p3", "*.jsonl"))):
        ds = os.path.basename(f).split("_")[0]
        T = sp[ds].item_titles
        for cond in ("blind", "grounded"):
            rs = [r for r in read(f) if r["condition"] == cond]
            cited = [p for r in rs for p in r["cited_support_rank"]]
            kinds = Counter()
            for r in rs:
                if "cited_titles" not in r:
                    continue
                known = {canon(T.get(i, "")) for i in r["cited"]}
                allt = {canon(x) for x in T.values()} if not hasattr(main, ds) else getattr(main, ds)
                setattr(main, ds, allt)
                for ct in r["cited_titles"]:
                    k = canon(ct)
                    if k in known:
                        continue
                    kinds["target" if k == canon(T.get(r["target"], "")) else "catalogue" if k in allt else "other"] += 1
            nc = [r["n_cited"] for r in rs]
            print(f"{os.path.basename(f)[:-6]:26s} {cond:9s} n={len(rs)} parse={np.mean([r['parse_ok'] for r in rs]):.3f} "
                  f"n_cited={np.mean(nc):.2f} lt3={np.mean([x < 3 for x in nc]):.3f} none_matched={np.mean([not r['cited'] for r in rs]):.3f} "
                  f"in_top5(of matched)={np.mean([p < 5 for p in cited]):.3f} in_top3(of matched)={np.mean([p < 3 for p in cited]):.3f} "
                  f"all3top3={np.mean([r['prec_vs_exact'] > .99 for r in rs]):.3f} supports(delta<0)={np.mean([x < 0 for r in rs for x in r['cited_support_delta']]):.3f} "
                  f"nonmatch={dict(kinds)} ncited_total={sum(nc)}")
    for ds in ("ml1m", "yelp"):
        rs = [r for r in read(glob.glob(os.path.join(R, "p3", f"{ds}_*llama*.jsonl"))[0]) if r["condition"] == "blind"]
        dup = []
        for u in {r["user"] for r in rs}:
            it = sp[ds].train.indices[sp[ds].train.indptr[u]:sp[ds].train.indptr[u + 1]] if hasattr(sp[ds].train, "indptr") else []
            ns = [norm(T2) for T2 in (sp[ds].item_titles.get(int(i), "") for i in it)]
            dup.append(len(ns) != len(set(ns)))
        print(ds, "E* valid %.3f" % np.mean([r["exact_greedy_valid"] for r in rs]), "median size %.1f" % np.median([r["exact_greedy_size"] for r in rs]),
              "mean %.1f" % np.mean([r["exact_greedy_size"] for r in rs]), "profile %.1f" % np.mean([r["n_items"] for r in rs]),
              "E* size<=3 %.3f" % np.mean([bool(r["exact_greedy_valid"]) and r["exact_greedy_size"] <= 3 for r in rs]),
              "users with repeated names %.3f" % np.mean(dup), "n_head %.3f" % np.mean([r["target_head"] == 0 for r in rs]))


if __name__ == "__main__":
    main()
