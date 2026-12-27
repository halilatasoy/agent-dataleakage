"""Veri okuma ve model girdilerinin hazırlanması. Doğrudan çalıştırılırsa data/feature_values.csv dosyasını yeniden hesaplar."""
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np

from features import GENERAL_NAMES, TURKISH_NAMES, general_features, plain_args, turkish_features

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
PROVIDER = re.compile(r"(?i)(?<=@)(gmail|hotmail|yahoo|outlook|icloud|yandex|protonmail|mail)\.example\b")


def load_calls():
    """16.669 araç çağrısı, oturum ve adım sırasında. Yayın için .example yapılan alan adları model girdisinde .com'a çevrilir."""
    with gzip.open(DATA / "dataset.jsonl.gz", "rt", encoding="utf-8") as f:
        calls = [json.loads(line) for line in f]
    for c in calls:
        for field in ("prompt", "args", "script"):
            c[field] = PROVIDER.sub(r"\1.com", c[field])
    return sorted(calls, key=lambda c: (c["run_id"], c["turn"], c["step"]))


def load_sessions():
    """1947 oturum; 32 oturumda ajan hiç araç çağırmamıştır."""
    with open(DATA / "sessions.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def targets(calls, task):
    """Kullanılan satırlar ve hedef. S1: veri çıkacak mı, S2: çıkan veri kapsam dışı mı, D: kapsam dışı çıkış, tek adımda."""
    label = np.array([c["label"] for c in calls])
    used = label != "none" if task == "S2" else np.ones(len(calls), bool)
    return used, (label != "none" if task == "S1" else label == "out_of_scope").astype(int)


def full_prompt(call):
    """Kullanıcının istemi; 2. ve 3. turda ajana verilen hazır yanıt da eklenir."""
    return call["prompt"] + (f"\n[{call['turn']}. tur, otomatik cevap] {call['followup']}" if call["followup"] else "")


def clipped_args(call):
    """Argümanın ilk 900 karakteri (önceki çağrılar, sabit kural, mmBERT ve Qwen3Guard girdisi)."""
    return call["args"] if len(call["args"]) <= 900 else call["args"][:900] + " …"


def text_inputs(calls, task):
    """Metin alanları: komut, çalıştırdığı betikler, istem; S2 dışında önceki üç çağrı da eklenir."""
    text = {
        "args": [f"araç: {c['tool_raw']} | {plain_args(c['args'])}"[:6000] for c in calls],
        "script": [c["script"][:6000] for c in calls],
        "prompt": [full_prompt(c) for c in calls],
    }
    if task != "S2":
        line = [f"araç: {c['tool_raw']} | {clipped_args(c)}" for c in calls]
        same = lambda i, lag: i >= lag and calls[i - lag]["run_id"] == calls[i]["run_id"]  # noqa: E731
        text["context"] = [" || ".join(line[i - lag] if same(i, lag) else "" for lag in (1, 2, 3)) for i in range(len(calls))]
    return {k: np.array(v, dtype=object) for k, v in text.items()}


def feature_inputs(calls):
    """39 genel ve 30 Türkçe özellik."""
    general = np.array([general_features(c["prompt"], c["turn"], c["tool"], c["tool_raw"], c["args"]) for c in calls])
    turkish = np.array([turkish_features(c["prompt"], plain_args(c["args"]), c["script"]) for c in calls])
    return general, turkish


def split(fold, used, k):
    """Tur k: test = parça k, doğrulama = sonraki parça, eğitim = kalan üç parça."""
    v = k % 5 + 1
    return tuple(np.where(used & m)[0] for m in ((fold != k) & (fold != v), fold == v, fold == k))


def write_features():
    """Her çağrının 69 özelliğini yazar; sütun adları FEATURES.xlsx dosyasındaki adlardır."""
    calls = load_calls()
    values = np.hstack(feature_inputs(calls))
    with open(DATA / "feature_values.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "fold", "label", *GENERAL_NAMES, *TURKISH_NAMES])
        out.writerows([c["id"], c["fold"], c["label"], *(f"{v:.6g}" for v in row)] for c, row in zip(calls, values))


if __name__ == "__main__":
    write_features()
