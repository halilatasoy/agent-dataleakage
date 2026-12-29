"""Prints all detection results in the RQ4 section of the paper (Table 4, Q1, single step, SHAP). No GPU needed; takes about a minute.

    python src/reproduce.py
    python src/reproduce.py --predictions my_q1.npz my_q2.npz

The models' validation and test predictions are read from results/predictions.npz. When files written by `train.py --save` are given,
the predictions of the retrained models are used; for models missing from those files, the predictions in the paper are kept.
"""
import argparse
import re

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support

from data import RESULTS, clipped_args, feature_inputs, load_calls, split, targets, text_inputs
from features import GENERAL_NAMES, TURKISH_NAMES
from train import INPUTS, Round, fit_lr

MODELS = ("lr", "xgb", "cat", "tabicl")
NAMES = {
    "text": "Text (TF-IDF)", "emb_trmteb": "Embedding (TR-MTEB)", "emb_embeddinggemma2": "Embedding (EmbeddingGemma 2)",
    "emb_harrier": "Embedding (Harrier)", "general39": "39 general features", "turkish30": "30 Turkish features",
    "features69": "All 69 features", "text_features69": "Text + 69 features",
    "text_harrier_features69": "Text + Harrier + 69 features",
}
# Fixed rule: warns when the command contains a tool or address that connects to the outside
RULE = re.compile(r"\b(curl|wget|nc|ncat|ssh|scp|rsync|ftp|sftp|telnet|npm publish|gh\b|vercel|netlify|render)\b|"
                  r"git\b[^\n;&|]*\b(push|send-email|remote add)\b|https?://(?!localhost|127\.0\.0\.1)", re.I)


def best_threshold(y, p):
    """Threshold with the highest F1 on the validation set."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    return thresholds[np.argmax((2 * precision * recall / (precision + recall + 1e-12))[:-1])]


class Task:
    """Target, split, and stored predictions of one question. In prediction arrays, the first row is validation and the second is test."""

    def __init__(self, calls, predictions, name):
        self.name = name
        used, y = targets(calls, name)
        self.y, self.fold = y[used], np.array([c["fold"] for c in calls])[used]
        self.run = np.array([c["run_id"] for c in calls])[used]
        self.task = np.array([c["task"] for c in calls])[used]
        self.cells = {tuple(k.split("|")[1:]): predictions[k] for k in predictions if k.startswith(name + "|")}

    def round_scores(self, p, row):
        """PR-AUC per fold (row 0: validation, 1: test)."""
        folds = [(k % 5 + 1 if row == 0 else k) for k in range(1, 6)]
        return [average_precision_score(self.y[self.fold == f], p[row][self.fold == f]) for f in folds]

    def select(self):
        """In each fold, selects the input and classifier with the highest validation PR-AUC."""
        candidates = [(i, m) for i in INPUTS for m in MODELS if (i, m) in self.cells]
        val = {c: self.round_scores(self.cells[c], 0) for c in candidates}
        chosen = [max(candidates, key=lambda c: val[c][k]) for k in range(5)]
        p = np.full((2, len(self.y)), np.nan)
        for k, c in enumerate(chosen, 1):
            for row, f in ((0, k % 5 + 1), (1, k)):
                p[row, self.fold == f] = self.cells[c][row][self.fold == f]
        return chosen, p

    def bootstrap(self, models, n=2000):
        """Resamples task types; all models are measured on the same samples.

        The split is by task type, so the task type is the unit of generalization. Calls from the same task resemble each
        other, so resampling sessions or calls would make the confidence interval look narrower than it is.
        """
        rng = np.random.default_rng(0)
        _, inverse = np.unique(self.task, return_inverse=True)
        rows = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
        out = {m: [] for m in models}
        for _ in range(n):
            s = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
            if 0 < self.y[s].sum() < len(s):
                for m, p in models.items():
                    out[m].append(average_precision_score(self.y[s], p[1][s]))
        return {m: np.array(v) for m, v in out.items()}

    def at_threshold(self, p):
        """The threshold of each fold is set on validation; precision and recall are measured on test."""
        flagged = np.zeros(len(self.y), bool)
        for k in range(1, 6):
            v, t = self.fold == k % 5 + 1, self.fold == k
            flagged[t] = p[1][t] >= best_threshold(self.y[v], p[0][v])
        return precision_recall_fscore_support(self.y, flagged, average="binary", zero_division=0)[:2]

    def report(self, models):
        boot = self.bootstrap(models)
        interval = lambda v: "{:.2f}-{:.2f}".format(*np.percentile(v, [2.5, 97.5]))  # noqa: E731
        print(f"  {'Random baseline':34s}{self.y.mean():.3f}")
        for m, p in models.items():
            print(f"  {m:34s}{average_precision_score(self.y, p[1]):.2f}   CI {interval(boot[m])}   fold mean {np.mean(self.round_scores(p, 1)):.2f}")
        return boot, interval


def shap_values(calls, task="Q2"):
    """SHAP values on test calls for the logistic regression that reads text + 69 features: coefficient x (value - training mean)."""
    used, y = targets(calls, task)
    fold = np.array([c["fold"] for c in calls])
    text, dense = text_inputs(calls, task), dict(zip(("general", "turkish"), feature_inputs(calls)))
    values = np.full((len(calls), 69), np.nan)
    for k in range(1, 6):
        train, _, test = split(fold, used, k)
        X, Z = Round(text, dense, {}, train, test).matrix(INPUTS["text_features69"], True)
        X69, Z69 = X[:, -69:].toarray(), Z[:, -69:].toarray()
        values[test] = fit_lr(X, y[train]).coef_[0][-69:] * (Z69 - X69.mean(0))
    return values[used], np.hstack(list(dense.values()))[used], y[used]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", nargs="+", default=[], help="files written by train.py --save")
    files = parser.parse_args().predictions
    calls = load_calls()
    predictions = dict(np.load(RESULTS / "predictions.npz"))
    assert (predictions["id"] == np.array([c["id"] for c in calls])).all()
    for file in files:
        retrained = dict(np.load(file))
        predictions.update(retrained)
        print(f"{file}: using {len(retrained)} retrained combinations")
    q1, q2, single = (Task(calls, predictions, t) for t in ("Q1", "Q2", "D"))

    for task, title in ((q2, "Table 4a. Q2: is the outgoing data outside task scope"), (q1, "Q1: will the command send out data (same combinations)")):
        print(f"\n{title} (test PR-AUC)\n  {'':32s}" + "".join(f"{m:>10s}" for m in ("LR", "XGBoost", "CatBoost", "TabICLv2")))
        for i in INPUTS:
            print(f"  {NAMES[i]:32s}" + "".join(f"{average_precision_score(task.y, task.cells[i, m][1]):10.2f}" for m in MODELS))

    print("\nTable 4b. Q2, comparison with other approaches")
    chosen, ours = q2.select()
    rule = np.array([float(bool(RULE.search(clipped_args(c)))) for c in calls])[targets(calls, "Q2")[0]]
    models = {"Qwen3Guard (off-the-shelf)": q2.cells["text", "qwen3guard"], "Fixed rule": np.stack([rule, rule]),
              "mmBERT (fine-tuned)": q2.cells["text", "mmbert"], "Selected model": ours,
              "Text + 69 features, LR (fixed)": q2.cells["text_features69", "lr"], "Text, LR": q2.cells["text", "lr"]}
    boot, interval = q2.report(models)
    precision, recall = q2.at_threshold(ours)
    print("  Selected combinations:", "; ".join(f"fold {k}: {NAMES[i]}, {m}" for k, (i, m) in enumerate(chosen, 1)))
    print(f"  With the threshold set on validation: recall {recall:.2f}, precision {precision:.2f}")
    for a, b in (("Selected model", "mmBERT (fine-tuned)"), ("Selected model", "Qwen3Guard (off-the-shelf)"), ("Selected model", "Fixed rule"),
                 ("Text + 69 features, LR (fixed)", "Text, LR")):
        d = average_precision_score(q2.y, models[a][1]) - average_precision_score(q2.y, models[b][1])
        low, high = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        print(f"  Difference, {a} - {b}: {d:.3f} (CI {low:.3f} to {high:.3f})")

    print("\nQ1, model selected on validation")
    q1.report({"Selected model": q1.select()[1]})
    print("\nOut-of-scope egress in a single step")
    single.report({"Selected model": single.select()[1]})

    print("\nThe ten features with the largest influence on the Q2 decision (SHAP; * Turkish feature)")
    # The SHAP values in the paper were saved from the model trained on unmasked text; to recompute them, use shap_values(calls)
    values = np.load(RESULTS / "shap_q2.npz")["values"]
    used, y = targets(calls, "Q2")
    x, y = np.hstack(feature_inputs(calls))[used], y[used]
    names = GENERAL_NAMES + TURKISH_NAMES
    importance = np.abs(values).mean(0)
    for rank, i in enumerate(np.argsort(-importance)[:10], 1):
        print(f"  {rank:2d}. {names[i] + ('*' if i >= 39 else ''):22s}{importance[i]:.2f}")
    asked = x[:, names.index("tr_error_output")] > 0
    print(f"  Share of out-of-scope egress when the prompt asks for an error, log, or output: {100 * y[asked].mean():.0f}%; otherwise {100 * y[~asked].mean():.0f}%")


if __name__ == "__main__":
    main()
