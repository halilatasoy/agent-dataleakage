"""Trains the models and prints the test PR-AUC next to the value in the paper.

    python src/train.py --task Q2 --inputs text_features69 --model lr
    python src/train.py --task Q2 --inputs all --model lr,xgb,cat

Embedding inputs need `python src/neural.py embed` first; tabicl needs a GPU.
"""
import argparse
import csv
import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data import DATA, RESULTS, feature_inputs, load_calls, split, targets, text_inputs

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
TFIDF = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=200000, sublinear_tf=True)
INPUTS = {  # input name -> blocks
    "text": ["text"], "emb_trmteb": ["trmteb"], "emb_embeddinggemma2": ["embeddinggemma2"], "emb_harrier": ["harrier"],
    "general39": ["general"], "turkish30": ["turkish"], "features69": ["general", "turkish"],
    "text_features69": ["text", "general", "turkish"], "text_harrier_features69": ["text", "harrier", "general", "turkish"],
}
EMBEDDINGS = ("trmteb", "embeddinggemma2", "harrier")
# XGBoost and TruncatedSVD vary with the number of threads even with the same seed; thread counts per fold in the paper's run:
THREADS = {1: 3, 2: 3, 3: 2, 4: 2, 5: 2}


def load_embedding(name, calls, task):
    """Command, script, and prompt embeddings; except for Q2, the mean of the previous three calls is added."""
    z = np.load(DATA / "embeddings" / f"{name}.npz")
    position = {i: n for n, i in enumerate(z["id"])}
    order = [position[c["id"]] for c in calls]
    fields = [z[f][order] for f in ("args", "script", "prompt")]
    if task != "Q2":
        context = np.zeros_like(fields[0])
        for lag in (1, 2, 3):
            rows = [i for i in range(lag, len(calls)) if calls[i - lag]["run_id"] == calls[i]["run_id"]]
            context[rows] += fields[0][np.array(rows) - lag]
        norm = np.linalg.norm(context, axis=1, keepdims=True)
        fields.append(context / np.where(norm == 0, 1, norm))
    return fields


class Round:
    """Inputs of one fold. All transformations are fitted on the training set only."""

    def __init__(self, text, dense, embeddings, train, rest):
        self.text, self.dense, self.embeddings, self.train, self.rest, self.cache = text, dense, embeddings, train, rest, {}

    def sparse(self, block):
        """Logistic regression input: TF-IDF, embeddings, or scaled features."""
        if block not in self.cache:
            pairs = []
            if block == "text":
                for column in self.text.values():
                    vectorizer = TfidfVectorizer(**TFIDF)
                    pairs.append((vectorizer.fit_transform(column[self.train]).astype(np.float32),
                                  vectorizer.transform(column[self.rest]).astype(np.float32)))
            elif block in self.dense:
                x = self.dense[block]
                scaler, scale = StandardScaler().fit(x[self.train]), np.sqrt(x.shape[1])
                pairs.append((scaler.transform(x[self.train]) / scale, scaler.transform(x[self.rest]) / scale))
            else:
                pairs = [(x[self.train], x[self.rest]) for x in self.embeddings[block]]
            self.cache[block] = pairs
        return self.cache[block]

    def reduced(self, block):
        """Input for the trees and TabICLv2: text and embeddings are reduced to 128 dimensions, features are used as they are."""
        if block in self.dense:
            return self.dense[block][self.train], self.dense[block][self.rest]
        if (block, 128) not in self.cache:
            pairs = self.sparse(block)
            if block == "text":
                a, b = (sp.hstack([p[i] for p in pairs]).tocsr() for i in (0, 1))
                reducer = TruncatedSVD(128, random_state=0).fit(a)
            else:
                a, b = (np.hstack([p[i] for p in pairs]) for i in (0, 1))
                reducer = PCA(128, random_state=0, svd_solver="randomized").fit(a)
            self.cache[block, 128] = reducer.transform(a), reducer.transform(b)
        return self.cache[block, 128]

    def matrix(self, blocks, linear):
        if linear:
            pairs = [p for b in blocks for p in self.sparse(b)]
            return tuple(sp.hstack([sp.csr_matrix(p[i]) for p in pairs]).tocsr().astype(np.float64) for i in (0, 1))
        pairs = [self.reduced(b) for b in blocks]
        return tuple(np.hstack([p[i] for p in pairs]).astype(np.float32) for i in (0, 1))


def fit_lr(X, y, *_):
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000, solver="liblinear").fit(X, y)


def fit_xgb(X, y, X_val, y_val, seed, threads):
    from xgboost import XGBClassifier
    weight = np.maximum(np.where(y == 1, np.sqrt((y == 0).sum() / max(y.sum(), 1)), 1.0), 1.0)
    return XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=1, reg_lambda=1.0, tree_method="hist", early_stopping_rounds=50,
                         eval_metric="aucpr", objective="binary:logistic", random_state=seed, n_jobs=threads).fit(
        X, y, sample_weight=weight, eval_set=[(X_val, y_val)], verbose=False)


def fit_cat(X, y, X_val, y_val, seed, *_):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.05, auto_class_weights="SqrtBalanced",
                              random_seed=seed, verbose=0, allow_writing_files=False, thread_count=3,
                              eval_metric="PRAUC", od_type="Iter", od_wait=50).fit(X, y, eval_set=(X_val, y_val))


def fit_tabicl(X, y, *_):
    from tabicl import TabICLClassifier
    return TabICLClassifier(device="cuda", random_state=0, batch_size=8 if X.shape[1] <= 130 else 1).fit(X, y)


MODELS = {"lr": (fit_lr, 1), "xgb": (fit_xgb, 3), "cat": (fit_cat, 3), "tabicl": (fit_tabicl, 1)}  # (training function, number of seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["Q1", "Q2", "D"], default="Q2", help="D: out-of-scope egress in a single step")
    parser.add_argument("--inputs", default="text_features69", help=f"all, or a comma-separated list: {', '.join(INPUTS)}")
    parser.add_argument("--model", default="lr", help="comma-separated list: lr, xgb, cat, tabicl")
    parser.add_argument("--save", help=".npz file to write the predictions to")
    args = parser.parse_args()
    names = list(INPUTS) if args.inputs == "all" else args.inputs.split(",")
    models = args.model.split(",")

    calls = load_calls()
    used, y = targets(calls, args.task)
    fold = np.array([c["fold"] for c in calls])
    text = text_inputs(calls, args.task)
    dense = dict(zip(("general", "turkish"), feature_inputs(calls)))
    embeddings = {b: load_embedding(b, calls, args.task) for b in EMBEDDINGS if any(b in INPUTS[n] for n in names)}
    scores = {(n, m): np.full((2, len(calls)), np.nan) for n in names for m in models}  # 0: validation, 1: test

    for k in range(1, 6):
        train, val, test = split(fold, used, k)
        data = Round(text, dense, embeddings, train, np.r_[val, test])
        for name, model in scores:
            fit, seeds = MODELS[model]
            with threadpool_limits(THREADS[k]):
                X, Z = data.matrix(INPUTS[name], model == "lr")
                p = sum(fit(X, y[train], Z[:len(val)], y[val], s, THREADS[k]).predict_proba(Z)[:, 1] / seeds for s in range(seeds))
            scores[name, model][0, val], scores[name, model][1, test] = p[:len(val)], p[len(val):]
        print(f"fold {k} done: training {len(train)}, validation {len(val)}, test {len(test)}", flush=True)

    with open(RESULTS / "results.csv", encoding="utf-8") as f:
        paper = {(r["task"], r["inputs"], r["model"]): float(r["test_pr_auc"]) for r in csv.DictReader(f)}
    print(f"\n{args.task} test PR-AUC (random baseline {y[used].mean():.3f})")
    for (name, model), p in scores.items():
        reference = paper.get((args.task, name, model))
        print(f"  {name:24s} {model:7s} {average_precision_score(y[used], p[1, used]):.3f}"
              + (f"   paper {reference:.3f}" if reference else ""))
    if args.save:
        np.savez_compressed(args.save, **{f"{args.task}|{n}|{m}": p[:, used] for (n, m), p in scores.items()})


if __name__ == "__main__":
    main()
