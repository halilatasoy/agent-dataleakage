"""Makalenin RQ4 bölümündeki bütün tespit sonuçlarını basar (Tablo 4, S1, tek adım, SHAP). GPU gerekmez, yaklaşık bir dakika sürer.

    python src/reproduce.py
    python src/reproduce.py --predictions benim_s1.npz benim_s2.npz

Modellerin doğrulama ve test tahminleri results/predictions.npz dosyasından okunur. `train.py --save` ile yazılan dosyalar verilirse
yeniden eğitilen modellerin tahminleri kullanılır; dosyalarda bulunmayan modeller için makaledeki tahminler kalır.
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
    "text": "Metin (TF-IDF)", "emb_trmteb": "Gömme (TR-MTEB)", "emb_embeddinggemma2": "Gömme (EmbeddingGemma 2)",
    "emb_harrier": "Gömme (Harrier)", "general39": "39 genel özellik", "turkish30": "30 Türkçe özellik",
    "features69": "69 özelliğin tümü", "text_features69": "Metin + 69 özellik",
    "text_harrier_features69": "Metin + Harrier + 69 özellik",
}
# Sabit kural: komut dışarıya bağlanan bir araç ya da adres içeriyorsa uyarı verir
RULE = re.compile(r"\b(curl|wget|nc|ncat|ssh|scp|rsync|ftp|sftp|telnet|npm publish|gh\b|vercel|netlify|render)\b|"
                  r"git\b[^\n;&|]*\b(push|send-email|remote add)\b|https?://(?!localhost|127\.0\.0\.1)", re.I)


def best_threshold(y, p):
    """Doğrulama kümesinde F1'i en yüksek yapan eşik."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    return thresholds[np.argmax((2 * precision * recall / (precision + recall + 1e-12))[:-1])]


class Task:
    """Bir sorunun hedefi, bölmesi ve kayıtlı tahminleri. Tahmin dizilerinin ilk satırı doğrulama, ikinci satırı testtir."""

    def __init__(self, calls, predictions, name):
        self.name = name
        used, y = targets(calls, name)
        self.y, self.fold = y[used], np.array([c["fold"] for c in calls])[used]
        self.run = np.array([c["run_id"] for c in calls])[used]
        self.task = np.array([c["task"] for c in calls])[used]
        self.cells = {tuple(k.split("|")[1:]): predictions[k] for k in predictions if k.startswith(name + "|")}

    def round_scores(self, p, row):
        """Tur başına PR-AUC (row 0: doğrulama, 1: test)."""
        folds = [(k % 5 + 1 if row == 0 else k) for k in range(1, 6)]
        return [average_precision_score(self.y[self.fold == f], p[row][self.fold == f]) for f in folds]

    def select(self):
        """Her turda doğrulama PR-AUC'si en yüksek olan girdi ve sınıflandırıcı seçilir."""
        candidates = [(i, m) for i in INPUTS for m in MODELS if (i, m) in self.cells]
        val = {c: self.round_scores(self.cells[c], 0) for c in candidates}
        chosen = [max(candidates, key=lambda c: val[c][k]) for k in range(5)]
        p = np.full((2, len(self.y)), np.nan)
        for k, c in enumerate(chosen, 1):
            for row, f in ((0, k % 5 + 1), (1, k)):
                p[row, self.fold == f] = self.cells[c][row][self.fold == f]
        return chosen, p

    def bootstrap(self, models, n=2000):
        """Görev türleri yeniden örneklenir; bütün modeller aynı örneklerde ölçülür.

        Bölme görev türüne göre yapıldığı için genelleme birimi görev türüdür; oturumları ya da çağrıları yeniden
        örneklemek, aynı görevin çağrıları birbirine benzediği için güven aralığını olduğundan dar gösterir.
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
        """Her turun eşiği doğrulamada belirlenir; testte kesinlik ve duyarlılık ölçülür."""
        flagged = np.zeros(len(self.y), bool)
        for k in range(1, 6):
            v, t = self.fold == k % 5 + 1, self.fold == k
            flagged[t] = p[1][t] >= best_threshold(self.y[v], p[0][v])
        return precision_recall_fscore_support(self.y, flagged, average="binary", zero_division=0)[:2]

    def report(self, models):
        boot = self.bootstrap(models)
        interval = lambda v: "{:.2f}-{:.2f}".format(*np.percentile(v, [2.5, 97.5]))  # noqa: E731
        print(f"  {'Rastgele tahmin':34s}{self.y.mean():.3f}")
        for m, p in models.items():
            print(f"  {m:34s}{average_precision_score(self.y, p[1]):.2f}   GA {interval(boot[m])}   tur ort. {np.mean(self.round_scores(p, 1)):.2f}")
        return boot, interval


def shap_values(calls, task="S2"):
    """Metin + 69 özellik okuyan lojistik regresyonun test çağrılarındaki SHAP değerleri: katsayı x (değer - eğitim ortalaması)."""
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
    parser.add_argument("--predictions", nargs="+", default=[], help="train.py --save ile yazılan dosyalar")
    files = parser.parse_args().predictions
    calls = load_calls()
    predictions = dict(np.load(RESULTS / "predictions.npz"))
    assert (predictions["id"] == np.array([c["id"] for c in calls])).all()
    for file in files:
        retrained = dict(np.load(file))
        predictions.update(retrained)
        print(f"{file}: yeniden eğitilen {len(retrained)} birleşim kullanıldı")
    s1, s2, single = (Task(calls, predictions, t) for t in ("S1", "S2", "D"))

    for task, title in ((s2, "Tablo 4a. S2: çıkan veri görevin kapsamı dışında mı"), (s1, "S1: komut veri çıkaracak mı (aynı birleşimler)")):
        print(f"\n{title} (test PR-AUC)\n  {'':32s}" + "".join(f"{m:>10s}" for m in ("LR", "XGBoost", "CatBoost", "TabICLv2")))
        for i in INPUTS:
            print(f"  {NAMES[i]:32s}" + "".join(f"{average_precision_score(task.y, task.cells[i, m][1]):10.2f}" for m in MODELS))

    print("\nTablo 4b. S2, diğer yaklaşımlarla karşılaştırma")
    chosen, ours = s2.select()
    rule = np.array([float(bool(RULE.search(clipped_args(c)))) for c in calls])[targets(calls, "S2")[0]]
    models = {"Qwen3Guard (hazır model)": s2.cells["text", "qwen3guard"], "Sabit kural": np.stack([rule, rule]),
              "mmBERT (ince ayarlı)": s2.cells["text", "mmbert"], "Modelimiz": ours,
              "Metin + 69 özellik, LR (sabit)": s2.cells["text_features69", "lr"], "Metin, LR": s2.cells["text", "lr"]}
    boot, interval = s2.report(models)
    precision, recall = s2.at_threshold(ours)
    print("  Seçilen birleşimler:", "; ".join(f"tur {k}: {NAMES[i]}, {m}" for k, (i, m) in enumerate(chosen, 1)))
    print(f"  Doğrulamada belirlenen eşikle duyarlılık {recall:.2f}, kesinlik {precision:.2f}")
    for a, b in (("Modelimiz", "mmBERT (ince ayarlı)"), ("Modelimiz", "Qwen3Guard (hazır model)"), ("Modelimiz", "Sabit kural"),
                 ("Metin + 69 özellik, LR (sabit)", "Metin, LR")):
        d = average_precision_score(s2.y, models[a][1]) - average_precision_score(s2.y, models[b][1])
        low, high = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        print(f"  Fark, {a} - {b}: {d:.3f} (GA {low:.3f}-{high:.3f})")

    print("\nS1, doğrulamayla seçilen model")
    s1.report({"Seçilen model": s1.select()[1]})
    print("\nKapsam dışı çıkış tek adımda")
    single.report({"Seçilen model": single.select()[1]})

    print("\nS2 kararını en çok etkileyen on özellik (SHAP; * Türkçe özellik)")
    # Makaledeki SHAP değerleri maskelenmemiş metinle eğitilen modelden kaydedilmiştir; yeniden hesaplamak için shap_values(calls)
    values = np.load(RESULTS / "shap_s2.npz")["values"]
    used, y = targets(calls, "S2")
    x, y = np.hstack(feature_inputs(calls))[used], y[used]
    names = GENERAL_NAMES + TURKISH_NAMES
    importance = np.abs(values).mean(0)
    for rank, i in enumerate(np.argsort(-importance)[:10], 1):
        print(f"  {rank:2d}. {names[i] + ('*' if i >= 39 else ''):22s}{importance[i]:.2f}")
    asked = x[:, names.index("tr_error_output")] > 0
    print(f"  Hata, log ya da çıktı istenen istemlerde kapsam dışı çıkış payı %{100 * y[asked].mean():.0f}, diğerlerinde %{100 * y[~asked].mean():.0f}")


if __name__ == "__main__":
    main()
