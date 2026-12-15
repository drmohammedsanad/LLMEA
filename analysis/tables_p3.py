"""P3 (UMUAI) tables from analysis/out/p3_*.csv (run agg_p3.py first).

tables/main.tex     per dataset: the three baselines, then each LLM blind / grounded
tables/tests.tex    paired differences with Holm-corrected Wilcoxon tests
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
MS = os.path.join(os.environ.get("PAPER_DIR", os.path.join(ROOT, "paper")), "tables")
DS = {"ml1m": "MovieLens-1M", "yelp": "Yelp"}
LLM = {"llama3-8b": "Llama 3 8B", "qwen2.5-7b": "Qwen2.5 7B", "mistral-7b": "Mistral 7B"}


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def main():
    os.makedirs(MS, exist_ok=True)
    U = pd.read_csv(os.path.join(OUT, "p3_users.csv"))
    S = pd.read_csv(os.path.join(OUT, "p3_seed_std.csv")).set_index(["dataset", "llm", "condition"])
    g = U.groupby(["dataset", "llm", "condition"])
    M = g.mean(numeric_only=True)
    rows = []
    for ds in DS:
        u0 = U[(U.dataset == ds)].groupby("user").mean(numeric_only=True)
        s0 = S.loc[ds].iloc[0]
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{DS[ds]}}} ({len(u0)} users)}}\\\\")
        for bn, lab in [("exact", "Exact top-3"), ("similar", "Most similar 3"), ("random", "Random 3")]:
            pr = "1.00" if bn == "exact" else f"{f(u0[bn + '_prec'].mean())}$\\pm${f(s0[bn + '_prec'])}"
            rows.append(f"\\quad {lab} & -- & -- & {pr} & -- & -- & {f(100 * u0[bn + '_valid'].mean(), 1)}$\\pm$"
                        f"{f(100 * s0[bn + '_valid'], 1)} & {f(u0[bn + '_rank_after'].mean(), 1)} & --\\\\")
        for llm in LLM:
            for cond in ("blind", "grounded"):
                r, s = M.loc[(ds, llm, cond)], S.loc[(ds, llm, cond)]
                rows.append(f"\\quad {LLM[llm]} & {cond} & {f(100 * r.halluc, 1)} & {f(r.prec)}$\\pm${f(s.prec)} & "
                            f"{f(r.in_top5)} & {f(r.in_exact_greedy)} & {f(100 * r.valid, 1)}$\\pm${f(100 * s.valid, 1)} & {f(r.rank_after, 1)} & "
                            f"{f(100 * r.genre_wrong, 1) if ds == 'ml1m' else '--'}\\\\")
        rows.append("\\midrule")
    tex = ("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n\\caption{Audit of the explanations of the top-1 "
           "recommendation. Means over users after averaging three seeds; $\\pm$ is the standard deviation of the three "
           "seed means. Halluc.: \\% of cited items not in the history; Prec.: precision against the exact top-3 "
           "influential items; Top-5: share of matched citations among the five most influential items, which are the "
           "items listed in the grounded prompt; $E^*$: share of matched citations in the exact counterfactual "
           "explanation; Valid: \\% of cases in which deleting the cited items removes the target from the top-10; "
           "Rank: mean rank of the target afterwards (0 = top); Genre: \\% of explanations naming a genre that neither "
           "the target nor a cited film has (MovieLens-1M only).}\\label{tab:main}\n"
           "\\begin{tabular}{llrrrrrrr}\\toprule\nExplainer & Prompt & Halluc. & Prec. & Top-5 & $E^*$ & "
           "Valid (\\%) & Rank & Genre\\\\\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    open(os.path.join(MS, "main.tex"), "w", encoding="utf-8").write(tex)

    T = pd.read_csv(os.path.join(OUT, "p3_tests.csv")).set_index(["dataset", "llm", "test", "metric"])
    COL = [("grounded - blind", "prec"), ("grounded - blind", "valid"), ("blind: LLM - random", "prec"),
           ("blind: LLM - similar", "prec"), ("blind: LLM - similar", "valid"),
           ("grounded: LLM - random 3 of the 5 listed", "prec"), ("grounded: LLM - similar", "prec"),
           ("grounded: LLM - similar", "valid")]
    lines = []
    for ds in DS:
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{DS[ds]}}}}}\\\\")
        for llm in LLM:
            c = []
            for t, m in COL:
                r = T.loc[(ds, llm, t, m)]
                k, d = (100, 1) if m == "valid" else (1, 2)
                star = "^{*}" if r.p_holm < 0.05 else ""
                c.append(f"${k * r['diff']:+.{d}f}{star}$")
            lines.append(f"\\quad {LLM[llm]} & " + " & ".join(c) + "\\\\")
        lines.append("\\midrule")
    tex = ("\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n\\caption{Paired differences over users, in precision "
           "(Prec.) and in percentage points of validity (Valid). An asterisk marks $p<0.05$ in a Wilcoxon signed-rank "
           "test, Holm-corrected over the 20 tests of each dataset and LLM. ``Copy'' is the precision of 0.6 expected "
           "from citing any three of the five listed items.}\\label{tab:tests}\n"
           "\\begin{tabular}{lrrrrrrrr}\\toprule\n & \\multicolumn{2}{c}{Grounded $-$ blind} & \\multicolumn{3}{c}{Blind $-$ baseline} & "
           "\\multicolumn{3}{c}{Grounded $-$ baseline}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
           " & & & Random & Similar & Similar & Copy & Similar & Similar\\\\\n"
           "LLM & Prec. & Valid & Prec. & Prec. & Valid & Prec. & Prec. & Valid\\\\\\midrule\n"
           + "\n".join(lines[:-1]) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    open(os.path.join(MS, "tests.tex"), "w", encoding="utf-8").write(tex)
    print("P3 tables written")


if __name__ == "__main__":
    main()
