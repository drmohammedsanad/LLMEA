# Auditing LLM explanations against exact counterfactuals

Code for the paper "Plausible but unfaithful: an exact counterfactual audit of LLM-written recommendation explanations" (under review).

The scripts ask local open-weight LLMs to explain iALS recommendations, with and without access to the model's exact counterfactual evidence, and score every cited item against that evidence (hallucination, precision, validity of the deletion).

## Exact counterfactual search

`rsbench/cf.py` implements the exact interaction-level counterfactual search used in
the paper. For a user u and a recommended item t, the user vector is the model's own
ridge fold-in on u's training profile. Deleting interactions updates its inverse exactly
by Sherman-Morrison downdates, so every counterfactual score is exact for the fitted item
factors (no retraining approximation). `explain(..., method="exact_greedy")` removes, at
each step, the interaction whose exact leave-one-out removal most lowers t's margin to
the N-th item, and stops when t leaves the top-N. `influence`, `first_order`,
`similarity` and `random` are the baselines. `check_removal` re-solves a user after
deleting a given set.

## Setup

Python 3.12 on CPU. All experiments in the paper ran on one Windows 11 desktop
with 4 to 8 threads.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows with an MKL build of NumPy you may need `set KMP_DUPLICATE_LIB_OK=TRUE`.
Every script resumes from the result files it finds, so a run can be stopped and
restarted.

The experiments ran on Windows 11 Pro with an Intel Core i7-14700 (20 cores, 28 threads)
and 32 GB RAM, CPU only, under Python 3.12.7 (Anaconda) with NumPy 1.26.4 (MKL),
SciPy 1.13.1, pandas 2.2.2 and Matplotlib 3.9.2. ALS and iALS are implemented in NumPy
(`rsbench/als.py`); no GPU or recommender library is needed.

## Data

Download the raw files yourself (their licences do not allow redistribution) and
place them under `data/raw/`:

| Dataset | File(s) expected in `data/raw/` | Source |
|---|---|---|
| MovieLens-1M | `ml-1m/ratings.dat`, `ml-1m/movies.dat`, `ml-1m/users.dat` | https://grouplens.org/datasets/movielens/1m/ |
| Amazon Books | `Books_rating.csv` (columns `Id, Title, User_id, review/score, review/time`) | Kaggle, "Amazon Books Reviews": https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews |
| Douban movies | `moviereviews_cleaned.txt` (tab-separated, columns `user_id, movie_id, rating, time`) | Kaggle, "Douban dataset (rating+review+side information)", research use only: https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |
| Yelp | `yelp_extracted/yelp_academic_dataset_review.json`, `yelp_extracted/yelp_academic_dataset_business.json` | https://business.yelp.com/data/resources/open-dataset/ |

Then build the processed benchmarks (k-core filtering, Amazon edition merging):

```
python prepare_data.py              # or e.g.  python prepare_data.py ml1m
```

This writes `data/processed/`. Set `RSBENCH_DATA` to use another folder.
Results go to `results/` (set `RSBENCH_RESULTS` to change it).

Only MovieLens-1M and Yelp are needed for this paper.

## Reproducing the paper

Hyper-parameters of ALS and iALS were tuned on the validation split:

```
python -m experiments.tune_als --datasets ml1m,amazon,douban,yelp --models ALS,iALS
```

The LLMs run locally through Ollama (https://ollama.com). Install it, then pull the three models:

```
ollama pull llama3:8b
ollama pull qwen2.5:7b
ollama pull mistral:7b
```

Runs (about two minutes per user and model on a CPU desktop):

```
python -m experiments.p3_llm_audit --dataset ml1m --model iALS --k 128 --lam 100 --alpha 1 --seeds 0,1,2 --users 150 --llm llama3:8b
python -m experiments.p3_llm_audit --dataset yelp --model iALS --k 128 --lam 1 --alpha 5 --seeds 0,1,2 --users 100 --llm llama3:8b
```

Repeat with `--llm qwen2.5:7b` and `--llm mistral:7b`. Then:

```
python analysis/agg_p3.py
python analysis/tables_p3.py
python analysis/checks_p3.py
python analysis/story_p3.py
```

## Outputs

`analysis/out/` holds the aggregated CSV files. Table and figure scripts write
LaTeX tables and PDF figures to `paper/` (set `PAPER_DIR` to change it). No
number in the paper is typed by hand: every table is produced by these scripts.

## Citation

[Citation to be added after publication.]

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
