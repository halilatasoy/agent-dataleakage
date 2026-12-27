"""69 özelliğin modele katkısını hesaplar. GPU gerekmez, birkaç dakika sürer.

    python src/contributions.py

results/feature_contributions.csv: her özelliğin S1 ve S2'deki ortalama mutlak SHAP değeri, sırası ve yönü.
results/group_contributions.csv: özellik grubu çıkarılıp model yeniden eğitildiğinde S2 başarısındaki değişim.
Model iki soruda da metin ile 69 özelliği birlikte okuyan lojistik regresyondur.
Depodaki iki dosya maskelenmemiş metinle hesaplanmıştır; betik maskeli metinle çalıştırılırsa değerler biraz değişir.
"""
import csv

import numpy as np
from sklearn.metrics import average_precision_score

from data import RESULTS, feature_inputs, load_calls, split, targets, text_inputs
from features import GENERAL_FEATURES, TURKISH_FEATURES
from reproduce import Task, shap_values
from train import INPUTS, Round, fit_lr

FEATURES = GENERAL_FEATURES + TURKISH_FEATURES
SETS = ["Genel"] * len(GENERAL_FEATURES) + ["Türkçe"] * len(TURKISH_FEATURES)
SIDES = {"S1": ("veri çıkacak", "veri çıkmayacak"), "S2": ("kapsam dışı", "kapsam içi")}


def feature_table(calls, task):
    """Özellik başına katkı. Yön, özelliğin değeri büyüdükçe kararın hangi yanıta yaklaştığını gösterir."""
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
    """Grup çıkarıldığında S2 test PR-AUC'si; aralık, görev türlerinin yeniden örneklenmesiyle hesaplanır."""
    used, y = targets(calls, "S2")
    fold = np.array([c["fold"] for c in calls])
    text, dense = text_inputs(calls, "S2"), dict(zip(("general", "turkish"), feature_inputs(calls)))
    groups = {("Genel", "Bütün genel özellikler"): [i for i in range(69) if SETS[i] == "Genel"],
              ("Türkçe", "Bütün Türkçe özellikler"): [i for i in range(69) if SETS[i] == "Türkçe"]}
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
    boot = Task(calls, {}, "S2").bootstrap(models)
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
    print(f"results/{name}: {len(rows)} satır")


def main():
    calls = load_calls()
    s1, s2 = feature_table(calls, "S1"), feature_table(calls, "S2")
    columns = ("shap", "rank", "direction", "calls_with_feature", "positive_pct_with", "positive_pct_without")
    write("feature_contributions.csv",
          ["no", "feature", "set", "group", "meaning", *(f"s2_{c}" for c in columns), *(f"s1_{c}" for c in columns)],
          [[i + 1, n, SETS[i], g, m, *s2[i], *s1[i]] for i, (n, g, m) in enumerate(FEATURES)])
    write("group_contributions.csv",
          ["set", "group", "features", "s2_pr_auc_all", "s2_pr_auc_without", "contribution", "ci_low", "ci_high"], group_table(calls))


if __name__ == "__main__":
    main()
