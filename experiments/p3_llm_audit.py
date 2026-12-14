"""P3 (UMUAI): when an LLM writes the explanation of a recommendation, how
often is it true?

For each sampled user u and the model's top-1 recommendation t:
  ground truth  exact leave-one-out effect of every profile item on t's
                margin (ridge fold-in identity) and an exact counterfactual
                deletion set E* (exact greedy greedy).
  LLM prompt    the user's rated items (title, genres, rating) and t; the
                LLM must name up to K past items that "led to" t, plus a short
                free-text explanation, as JSON.
  conditions    blind     : no model information (post-hoc rationalisation)
                grounded  : the prompt also lists the model's 5 most
                            influential items (exact LOO), unlabelled order
                            shuffled, so we can test faithful reporting.
Checks
  - item hallucination: cited items not in the user's profile
  - agreement with exact influence: precision@K against the exact top-K
  - necessity: delete the cited items; does t leave the top-N (exact
    re-solve)? rank drop compared with K random items and K most similar items
  - attribute claims: genres named in the text that t does not have

Output: results/p3/<ds>_<model>_<llm>.jsonl, one record per (seed, user, condition).
"""
import argparse
import json
import os
import re
import time
import urllib.request

import numpy as np

from rsbench import config as C
from rsbench.als import BiasedALS, ImplicitALS
from rsbench.cf import FoldInState, check_removal, explain, rank_of
from rsbench.data import load_split
from rsbench.metrics import eval_users

OLLAMA = "http://localhost:11434/api/generate"

PROMPT = """You are explaining a recommendation made by a recommender system.

The user rated these {domain} (title | categories | rating out of 5):
{profile}

The system recommended: {target}

{grounding}Task: name up to {K} items from the user's list above that most likely led the system to recommend "{target_title}", and give a one-paragraph explanation for the user.
Answer only with JSON of the form:
{{"items": ["<exact title from the list>", ...], "explanation": "<text>"}}"""

GROUND = ("For reference, the system's internal analysis found these rated items to be the most "
          "influential for this recommendation (in no particular order):\n{lst}\n\n")


def llm(model, prompt, temperature=0.0, seed=0, num_predict=350):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json",
                       "options": {"temperature": temperature, "seed": seed,
                                   "num_predict": num_predict, "num_ctx": 8192}}).encode()
    req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["response"]


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def canon(s):
    """Title key that ignores a trailing year and MovieLens-style inverted articles,
    so "Matrix, The (1999)", "The Matrix (1999)" and "The Matrix" all map to "the matrix"."""
    s = re.sub(r"\s*\(\d{4}\)\s*$", "", str(s).strip())
    m = re.match(r"^(.*), (The|A|An|Les|La|Le|L'|Il|Das|Der|Die|El)$", s, flags=re.I)
    if m:
        s = f"{m.group(2)} {m.group(1)}"
    return norm(s)


def build(model, hp, seed):
    if model == "ALS":
        return BiasedALS(k=hp["k"], lam=hp["lam"], iters=hp["iters"], seed=seed)
    return ImplicitALS(k=hp["k"], lam=hp["lam"], alpha=hp["alpha"], iters=hp["iters"], seed=seed)


def loo_effects(m, items, ratings, t, N):
    """Exact change of t's score margin when each profile item is deleted alone
    (negative = deleting it lowers t's score, i.e. the item supports t)."""
    st = FoldInState(m, items, ratings)
    th = st.loo_thetas(list(st.items))
    p0 = st.p
    d = (th[:, st.off:] - p0[None, :]) @ m.Q[t]
    return np.array(st.items), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml1m")
    ap.add_argument("--model", default="iALS")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--max_profile", type=int, default=60)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--llm", default="llama3:8b")
    ap.add_argument("--conditions", default="blind,grounded")
    ap.add_argument("--tag", default="p3")
    a = ap.parse_args()
    hp = dict(k=a.k, lam=a.lam, alpha=a.alpha, iters=a.iters)
    out_dir = os.path.join(C.RESULTS, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{a.dataset}_{a.model}_{a.llm.replace(':', '-')}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["seed"], r["user"], r["condition"]) for r in map(json.loads, open(path))}
    fout = open(path, "a")
    domain = {"ml1m": "movies", "yelp": "businesses", "amazon": "books"}.get(a.dataset, "items")

    sp = load_split(a.dataset, 0)
    titles, genres = sp.item_titles, sp.item_genres
    tusers = eval_users(sp, sp.test, None)
    # users whose whole profile fits in the prompt, so the LLM sees every item
    act = sp.user_act[tusers]
    pool = tusers[(act >= 5) & (act <= a.max_profile)]
    rng = np.random.default_rng(31)
    users = rng.choice(pool, min(a.users, len(pool)), replace=False)
    title_to_item = {}
    for seed in map(int, a.seeds.split(",")):
        m = build(a.model, hp, seed).fit(sp)
        for n, u in enumerate(users):
            u = int(u)
            items, ratings = m.profile(u)
            seen = list(map(int, items))
            s = m.rank_scores(m.P[u]); s[seen] = -np.inf
            t = int(np.argmax(s))
            its, d = loo_effects(m, items, ratings, t, a.N)
            order = its[np.argsort(d)]           # most supporting first
            exact_topK = [int(x) for x in order[:a.K]]
            e = explain(m, items, ratings, t, a.N, budget=20)
            prof_lines, idx, cidx = [], {}, {}
            for it, r in sorted(zip(items, ratings), key=lambda x: -x[1]):
                tt = titles.get(int(it), f"item {it}")
                idx[norm(tt)] = int(it)
                cidx.setdefault(canon(tt), []).append(int(it))
                g = genres.get(int(it), "")
                prof_lines.append(f"- {tt} | {g} | {r:g}")
            t_title = titles.get(t, f"item {t}")
            t_line = f"{t_title} | {genres.get(t, '')}"
            # baselines for the necessity test
            rnd = [int(x) for x in np.random.default_rng(u + seed).choice(items, a.K, replace=False)]
            Qn = m.Q / np.maximum(np.linalg.norm(m.Q, axis=1, keepdims=True), 1e-12)
            sim = [int(items[i]) for i in np.argsort(-(Qn[items] @ Qn[t]))[:a.K]]
            base = {}
            for nm, S in (("exact", exact_topK), ("random", rnd), ("similar", sim)):
                v, r0, r1 = check_removal(m, items, ratings, S, t, a.N)
                base[nm] = {"items": S, "valid": int(v), "rank_after": r1}
            for cond in a.conditions.split(","):
                if (seed, u, cond) in done:
                    continue
                grounding = ""
                if cond == "grounded":
                    g5 = [titles.get(int(x), str(x)) for x in order[:5]]
                    g5 = [g5[i] for i in np.random.default_rng(u).permutation(len(g5))]
                    grounding = GROUND.format(lst="\n".join(f"- {x}" for x in g5))
                prompt = PROMPT.format(domain=domain, profile="\n".join(prof_lines), target=t_line,
                                       grounding=grounding, K=a.K, target_title=t_title)
                t0 = time.time()
                try:
                    raw = llm(a.llm, prompt, seed=seed)
                    js = json.loads(raw)
                    cited_titles = [str(x) for x in js.get("items", [])][:a.K]
                    text = str(js.get("explanation", ""))
                    parse_ok = True
                except Exception as ex:  # malformed JSON or timeout: record, do not drop
                    raw, cited_titles, text, parse_ok = str(ex)[:300], [], "", False
                cited, halluc = [], 0
                for ct in cited_titles:
                    key = norm(ct)
                    hit = idx.get(key)
                    if hit is None:  # same title up to year / inverted article
                        c = cidx.get(canon(ct), [])
                        hit = c[0] if len(c) == 1 else None
                    if hit is None:  # tolerate small formatting differences
                        ck = canon(ct)
                        cands = {v for k2, v in idx.items() if key and (key in k2 or k2 in key)}
                        cands |= {v[0] for k2, v in cidx.items() if ck and len(v) == 1 and (ck in k2 or k2 in ck)}
                        hit = next(iter(cands)) if len(cands) == 1 else None
                    if hit is None:
                        halluc += 1
                    else:
                        cited.append(hit)
                cited = list(dict.fromkeys(cited))
                rec = {"seed": seed, "user": u, "condition": cond, "n_items": len(items),
                       "target": t, "target_head": int(sp.item_group[t]), "llm": a.llm,
                       "parse_ok": parse_ok, "n_cited": len(cited_titles), "n_halluc": halluc,
                       "cited_titles": cited_titles,
                       "cited": cited, "exact_topK": exact_topK,
                       "prec_vs_exact": len(set(cited) & set(exact_topK)) / a.K,
                       "in_exact_greedy": len(set(cited) & set(e["removed"])) / max(1, len(cited)),
                       "exact_greedy_size": len(e["removed"]), "exact_greedy_valid": e["valid"],
                       "baselines": base, "text": text, "secs": None}
                # rank of each cited item by exact support (0 = most supporting)
                pos = {int(x): i for i, x in enumerate(order)}
                rec["cited_support_rank"] = [pos[c] for c in cited]
                rec["cited_support_delta"] = [float(d[list(its).index(c)]) for c in cited]
                if cited:
                    v, r0, r1 = check_removal(m, items, ratings, cited, t, a.N)
                    rec["llm_valid"], rec["llm_rank_after"] = int(v), r1
                # genre claims in the text that the target does not have
                tg = set(norm(x) for x in re.split(r"[|,]", genres.get(t, "")) if x.strip())
                allg = set()
                for gs in genres.values():
                    allg.update(norm(x) for x in re.split(r"[|,]", gs) if x.strip())
                said = {g for g in allg if g and re.search(r"\b" + re.escape(g) + r"\b", norm(text))}
                rec["genres_said"] = sorted(said)
                rec["genres_wrong_for_target"] = sorted(said - tg - set().union(
                    *[set(norm(x) for x in re.split(r"[|,]", genres.get(int(c), ""))) for c in cited] or [set()]))
                rec["raw"] = raw if not parse_ok else None
                rec["secs"] = round(time.time() - t0, 1)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(f"s{seed} [{n + 1}/{len(users)}] u={u} {cond} cited={len(cited_titles)} "
                      f"halluc={halluc} prec={rec['prec_vs_exact']:.2f} valid={rec.get('llm_valid')} "
                      f"{rec['secs']}s", flush=True)


if __name__ == "__main__":
    main()
