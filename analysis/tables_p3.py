"""P3 (UMUAI) tables from analysis/out/p3_*.csv (run agg_p3.py first).

tables/main.tex     per dataset: the three baselines, then each LLM blind / grounded
tables/tests.tex    Holm-corrected Wilcoxon tests per dataset and LLM
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")), "tables")
DS = {"ml1m": "MovieLens-1M", "yelp": "Yelp"}
LLM = {"llama3-8b": "Llama 3 8B", "qwen2.5-7b": "Qwen 2.5 7B", "mistral-7b": "Mistral 7B"}


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def main():
    os.makedirs(MS, exist_ok=True)
    U = pd.read_csv(os.path.join(OUT, "p3_users.csv"))
    g = U.groupby(["dataset", "llm", "condition"])
    M = g.mean(numeric_only=True)
    N = g.user.nunique()
    rows = []
    for ds in DS:
        if ds not in set(U.dataset):
            continue
        u0 = U[(U.dataset == ds)].groupby("user").mean(numeric_only=True)
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{DS[ds]}}}}}\\\\")
        for bn, lab in [("exact", "Exact top-3"), ("similar", "Most similar 3"), ("random", "Random 3")]:
            rows.append(f"\\quad {lab} & -- & {len(u0)} & -- & {f(u0.get(bn + '_prec', pd.Series(dtype=float)).mean() if bn != 'exact' else 1.0)}"
                        f" & -- & {f(100 * u0[bn + '_valid'].mean(), 1)} & {f(u0[bn + '_rank_after'].mean(), 1)} & --\\\\")
        for llm in LLM:
            for cond in ("blind", "grounded"):
                k = (ds, llm, cond)
                if k not in M.index:
                    continue
                r = M.loc[k]
                rows.append(f"\\quad {LLM[llm]} & {cond} & {N.loc[k]} & {f(100 * r.halluc, 1)} & {f(r.prec)} & "
                            f"{f(r.in_exact_greedy)} & {f(100 * r.valid, 1)} & {f(r.rank_after, 1)} & "
                            f"{f(100 * r.genre_wrong, 1) if ds == 'ml1m' else '--'}\\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    tex = ("\\begin{table*}[t]\\centering\\small\n\\caption{Explanations of the top-1 recommendation (iALS, users with "
           "5--60 rated items, means over users after averaging three seeds). Halluc.: \\% of cited items not in the "
           "history; Prec.: share of cited items among the exact top-3 influential items; $E^*$: share in the exact "
           "counterfactual explanation; Valid: \\% of users for whom deleting the cited items removes the item from "
           "the top-10; Rank: rank of the item afterwards (0 = top); Genre: \\% of explanations naming a category "
           "the item does not have (MovieLens-1M only; see the text for Yelp).}\\label{tab:main}\n"
           "\\begin{tabular}{llrrrrrrr}\\toprule\nExplainer & Prompt & Users & Halluc.\\ (\\%) & Prec. & $E^*$ & "
           "Valid (\\%) & Rank & Genre (\\%)\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    open(os.path.join(MS, "main.tex"), "w", encoding="utf-8").write(tex)

    T = pd.read_csv(os.path.join(OUT, "p3_tests.csv"))
    lines = []
    for ds in DS:
        for llm in LLM:
            d = T[(T.dataset == ds) & (T.llm == llm)]
            for i, r in enumerate(d.itertuples()):
                lab = f"{DS[ds]} / {LLM[llm]}" if i == 0 else ""
                p = "$<$0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
                lines.append(f"{lab} & {r.test} & {r.metric.replace('_', ' ')} & {r.n} & {r.a:.3f} & {r.b:.3f} & {p}\\\\")
            if len(d):
                lines.append("\\midrule")
    lines = lines[:-1]
    tex = ("\\begin{table*}[t]\\centering\\small\n\\caption{Paired Wilcoxon tests over users, Holm-corrected within "
           "dataset and LLM. $a$ and $b$ are the means of the two sides of the comparison.}\\label{tab:tests}\n"
           "\\begin{tabular}{lllrrrr}\\toprule\nDataset / LLM & Comparison & Metric & $n$ & $a$ & $b$ & "
           "$p_{\\mathrm{Holm}}$\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    open(os.path.join(MS, "tests.tex"), "w", encoding="utf-8").write(tex)
    print("P3 tables written")


if __name__ == "__main__":
    main()
