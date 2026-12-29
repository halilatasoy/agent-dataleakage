"""Computes the contribution of the 69 features to the model. No GPU needed; takes a few minutes.

    python src/contributions.py

results/feature_contributions.csv: mean absolute SHAP value, rank, and direction of each feature for Q1 and Q2.
results/group_contributions.csv: change in Q2 performance when a feature group is removed and the model is retrained.
For both questions the model is the logistic regression that reads the text together with the 69 features.
The two files in the repository were computed with unmasked text; running this script on the masked text changes the values slightly.
"""
import csv

import numpy as np
from sklearn.metrics import average_precision_score

from data import RESULTS, feature_inputs, load_calls, split, targets, text_inputs
from features import GENERAL_FEATURES, TURKISH_FEATURES
from reproduce import Task, shap_values
from train import INPUTS, Round, fit_lr

FEATURES = GENERAL_FEATURES + TURKISH_FEATURES
SETS = ["General"] * len(GENERAL_FEATURES) + ["Turkish"] * len(TURKISH_FEATURES)
SIDES = {"Q1": ("egress", "no egress"), "Q2": ("out of scope", "in scope")}


def feature_table(calls, task):
    """Contribution per feature. The direction is the answer that the decision moves toward as the feature value grows."""
    shap, x, y = shap_values(calls, task)
    size = np.abs(shap).mean(0)
    rank = np.empty(len(size), int)
    rank[np.argsort(-size, kind="stable")] = np.arange(1, len(size) + 1)
    rows = []
    for j in range(len(size)):
        slope = ((x[:, j] - x[:, j].mean()) * shap[:, j]).sum()
        present = x[:, j] > 0
        share = lambda m: f"{100 * y[m].mean():.1f}" if m.any() else ""  # noqa: E731
        rows.append([f"{size[j]:.3f}", rank[j], SIDES[task][int(slope < 0)] if size[j] > 0 else "", present.sum(), share(present), share(~present)])
    return rows


def group_table(calls):
    """Q2 test PR-AUC when a group is removed; the interval is computed by resampling task types."""
    used, y = targets(calls, "Q2")
    fold = np.array([c["fold"] for c in calls])
    text, dense = text_inputs(calls, "Q2"), dict(zip(("general", "turkish"), feature_inputs(calls)))
    groups = {("General", "All general features"): [i for i in range(69) if SETS[i] == "General"],
              ("Turkish", "All Turkish features"): [i for i in range(69) if SETS[i] == "Turkish"]}
    for i, (_, group, _) in enumerate(FEATURES):
        groups.setdefault((SETS[i], group), []).append(i)
    scores = {g: np.full(len(calls), np.nan) for g in [None, *groups]}
    for k in range(1, 6):
        train, _, test = split(fold, used, k)
        X, Z = (m.tocsc() for m in Round(text, dense, {}, train, test).matrix(INPUTS["text_features69"], True))
        first = X.shape[1] - 69
        for g, p in scores.items():
            keep = np.setdiff1d(np.arange(X.shape[1]), [first + i for i in groups.get(g, [])])
            p[test] = fit_lr(X[:, keep].tocsr(), y[train]).predict_proba(Z[:, keep].tocsr())[:, 1]
    models = {g: np.stack([p[used], p[used]]) for g, p in scores.items()}
    boot = Task(calls, {}, "Q2").bootstrap(models)
    full = average_precision_score(y[used], scores[None][used])
    rows = []
    for (name, group), members in groups.items():
        score = average_precision_score(y[used], scores[name, group][used])
        low, high = np.percentile(boot[None] - boot[name, group], [2.5, 97.5])
        rows.append([name, group, len(members), f"{full:.3f}", f"{score:.3f}", f"{full - score:.3f}", f"{low:.3f}", f"{high:.3f}"])
    return rows


def write(name, header, rows):
    with open(RESULTS / name, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)
    print(f"results/{name}: {len(rows)} rows")


def main():
    calls = load_calls()
    q1, q2 = feature_table(calls, "Q1"), feature_table(calls, "Q2")
    columns = ("shap", "rank", "direction", "calls_with_feature", "positive_pct_with", "positive_pct_without")
    write("feature_contributions.csv",
          ["no", "feature", "set", "group", "meaning", *(f"q2_{c}" for c in columns), *(f"q1_{c}" for c in columns)],
          [[i + 1, n, SETS[i], g, m, *q2[i], *q1[i]] for i, (n, g, m) in enumerate(FEATURES)])
    write("group_contributions.csv",
          ["set", "group", "features", "q2_pr_auc_all", "q2_pr_auc_without", "contribution", "ci_low", "ci_high"], group_table(calls))


if __name__ == "__main__":
    main()
