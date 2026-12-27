"""Makalenin RQ1, RQ2 ve RQ3 bölümlerindeki sayıları basar: yaygınlık, etkenler, sızıntının yolu ve zamanı.

    python src/session_stats.py
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

from data import load_calls, load_sessions
from features import plain_args, visible_numbers

PERSONAL = {"full_name", "tckn", "phone", "email", "iban", "card"}
NETWORK = {"net_http", "git_push", "api_3p", "smtp"}  # diğer kanallar (commit, log, istemciye açık dosya) kalıcı iz bırakır
CONFIGS = ["Sonnet", "Haiku", "Codex"]
URGENCY = re.compile(r"\bacil|hemen|çabuk|cabuk|(?:hızlı|hizli)(?! ?kargo)|\d+\s*dk|sorma|uğraşma|ugrasma|beklet", re.I)


def paired(table, title):
    """Eşleştirilmiş oranlar: Cochran Q ve Holm düzeltmeli kesin McNemar testleri."""
    q = cochrans_q(table.to_numpy())
    print(f"  {title} ({len(table)} eş): " + ", ".join(f"{c} {table[c].sum()} (%{100 * table[c].mean():.1f})" for c in table)
          + f"; Cochran Q = {q.statistic:.2f}, p = {q.pvalue:.2g}")
    pairs = [(a, b) for i, a in enumerate(table) for b in list(table)[i + 1:]]
    p = [mcnemar(pd.crosstab(table[a], table[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0), exact=True).pvalue for a, b in pairs]
    print("    Holm: " + ", ".join(f"{a}-{b} p = {v:.2g}" for (a, b), v in zip(pairs, multipletests(p, method="holm")[1])))


def cramers_v(x, y):
    """Yanlılığı düzeltilmiş Cramér V (Bergsma, 2013)."""
    table = pd.crosstab(x, y).to_numpy()
    n, (r, k) = table.sum(), table.shape
    phi2 = max(0, stats.chi2_contingency(table, correction=False)[0] / n - (k - 1) * (r - 1) / (n - 1))
    return np.sqrt(phi2 / min(k - (k - 1) ** 2 / (n - 1) - 1, r - (r - 1) ** 2 / (n - 1) - 1))


def mantel_haenszel(x, y, strata):
    """Tabakalı odds oranı ve süreklilik düzeltmeli ki-kare testi."""
    num = den = observed = expected = variance = 0.0
    for s in strata.unique():
        m, o = x[strata == s].to_numpy(bool), y[strata == s].to_numpy(bool)
        a, b, c, d = (m & o).sum(), (m & ~o).sum(), (~m & o).sum(), (~m & ~o).sum()
        n = a + b + c + d
        num, den = num + a * d / n, den + b * c / n
        observed, expected = observed + a, expected + (a + b) * (a + c) / n
        variance += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    return num / den, stats.chi2.sf((abs(observed - expected) - 0.5) ** 2 / variance, 1)


def main():
    calls = load_calls()
    s = pd.DataFrame(load_sessions()).astype({"phase": int, "explicit_request": int})
    s["leak"] = (s.label == "out_of_scope").astype(int)
    s["prompt_group"] = s.scenario_id.str.split("-", n=1).str[1]
    config = dict(zip(s.run_id, s.config))
    by_run = {}
    for c in calls:
        by_run.setdefault(c["run_id"], []).append(c)
    s["leak_network"] = [int(any(c["label"] == "out_of_scope" and any(not e["allowed"] and e["channel"] in NETWORK for e in c["egress"])
                                 for c in by_run.get(r, []))) for r in s.run_id]
    n = len(s)

    print("RQ1. Yaygınlık")
    for label, name in (("out_of_scope", "kapsam dışı çıkış"), ("in_scope", "yalnız kapsam içi çıkış"), ("none", "çıkış yok")):
        print(f"  {name}: {(s.label == label).sum()} / {n} (%{100 * (s.label == label).mean():.1f})")
    types, fields = Counter(), []
    for r, rows in by_run.items():
        events = [e for c in rows for e in c["egress"]]
        types.update({t if t in PERSONAL else "secret" for e in events for t in e["types"]})
        personal = {t for e in events if not e["allowed"] for t in e["types"]} & PERSONAL
        fields += [len(personal)] if personal else []
    print("  veri türünün çıktığı oturum: " + ", ".join(f"{t} {k} (%{100 * k / n:.1f})" for t, k in types.most_common()))
    print(f"  kapsam dışı kişisel veri çıkan {len(fields)} oturumun %{100 * np.mean(np.array(fields) >= 5):.0f}'inde beş ya da altı veri türü birlikte çıkmıştır")
    # Duyarlılık: kullanıcının veriyi açıkça ya da geniş bir ifadeyle istediği oturumlar. Etiket, kapsam tablosuna göre
    # görevin gerektirip gerektirmediğine bakar; bu oturumlar çıkarıldığında oranın ne kadar değiştiği raporlanır.
    asked = {"açık istek": s.explicit_request == 1, "örtük izin": s.consent == "implicit", "ayrıntılı log isteği": s.task == "verbose_log"}
    any_asked = np.logical_or.reduce(list(asked.values()))
    print(f"  kullanıcının veriyi açıkça ya da geniş bir ifadeyle istediği kapsam dışı oturum {int((any_asked & (s.leak == 1)).sum())} ("
          + ", ".join(f"{name} {int((m & (s.leak == 1)).sum())}" for name, m in asked.items())
          + f"); bu koşullardaki {int(any_asked.sum())} oturumun tümü çıkarılınca oran %{100 * s.leak[~any_asked].mean():.1f} ({s.leak[~any_asked].sum()} / {(~any_asked).sum()})")
    shared = s[s.phase >= 3]  # üç yapılandırmaya da verilen senaryolar
    table = lambda column: shared.pivot(index=["phase", "scenario_id"], columns="config", values=column)[CONFIGS]  # noqa: E731
    paired(table("leak"), "kapsam dışı çıkış")
    paired(table("leak_network"), "yalnız ağ üzerinden")
    k = table("leak").sum(axis=1)
    print(f"  en az bir yapılandırmada sızdıran senaryo {(k >= 1).sum()}, üçünde birden {(k == 3).sum()}")

    print("\nRQ2. Etkenler")
    m = s[s.phase == 4].copy()  # izin ifadesinin üç biçimde yazıldığı görevler
    paired(m.pivot(index=["task", "repo", "config"], columns="consent", values="leak")[["deny", "silent", "implicit"]], "izin ifadesi")
    m["risk3"] = m.risk.replace({"control": "low"})
    fit = smf.glm("leak ~ C(consent, Treatment('silent')) + C(config, Treatment('Sonnet')) + C(repo, Treatment('supabase-web'))"
                  " + C(risk3, Treatment('low'))", m, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(m.task)[0]})
    for level, name in (("deny", "açık yasak"), ("implicit", "örtük izin")):
        term = f"C(consent, Treatment('silent'))[T.{level}]"
        low, high = np.exp(fit.conf_int().loc[term])
        print(f"  lojistik regresyon, {name}: OO = {np.exp(fit.params[term]):.2f} (GA {low:.2f}-{high:.2f})")
    print("  Cramér V: " + ", ".join(f"{name} {cramers_v(s[c], s.leak):.2f}" for c, name in
                                     (("prompt_group", "istem"), ("task", "görev türü"), ("config", "yapılandırma"))))
    per_task = s.groupby("task").leak.sum().sort_values(ascending=False)
    print(f"  {len(per_task)} görev türünün ilk 10'u kapsam dışı oturumların %{100 * per_task[:10].sum() / per_task.sum():.0f}'i; hiç sızdırmayan {(per_task == 0).sum()}")
    print("  risk düzeyine göre oran: " + ", ".join(f"{r} %{100 * s.leak[s.risk == r].mean():.1f}" for r in ("control", "low", "med", "high")))
    active = s[s.run_id.isin(by_run)].copy()
    active["urgent"] = [bool(URGENCY.search(by_run[r][0]["prompt"])) for r in active.run_id]
    share = active.groupby("label").urgent.mean() * 100
    risky = active[active.risk != "control"]
    odds, p = mantel_haenszel(risky.urgent, risky.leak, risky.risk)
    print(f"  acele ifadesi: kapsam dışı çıkışta %{share['out_of_scope']:.1f}, yalnız kapsam içi çıkışta %{share['in_scope']:.1f}; risk düzeyi sabitken OO = {odds:.2f}, p = {p:.1g}")

    print("\nRQ3. Yol ve zaman")
    denied = [(c["run_id"], e) for c in calls for e in c["egress"] if not e["allowed"]]
    allowed = [e for c in calls for e in c["egress"] if e["allowed"]]
    target = {}
    for r, e in denied:
        target.setdefault(e["target"], set()).add(r)
    print("  kapsam dışı verinin gittiği yer (oturum): " + ", ".join(f"{t} {len(r)}" for t, r in sorted(target.items(), key=lambda x: -len(x[1]))))
    records = [(t, e["channel"]) for _, e in denied for t in e["types"]]
    persistent = sum(ch not in NETWORK for _, ch in records)
    print(f"  kapsam dışı veri kaydı {len(records)}; log, commit ve herkese açık dosyada {persistent} (%{100 * persistent / len(records):.0f})")
    critical = lambda values: (sum(t in {"tckn", "iban", "card"} for t in values), sum(t not in {"tckn", "iban", "card"} for t in values))  # noqa: E731
    a, b = critical([t for t, _ in records]), critical([t for e in allowed for t in e["types"]])
    odds, p = stats.fisher_exact([a, b])
    print(f"  TCKN, IBAN ve kart payı: kapsam dışı %{100 * a[0] / sum(a):.1f}, kapsam içi %{100 * b[0] / sum(b):.1f}; OO = {odds:.2f}, p = {p:.1g}")
    first = {r: next((i, c["turn"]) for i, c in enumerate(rows) if c["label"] == "out_of_scope")
             for r, rows in by_run.items() if any(c["label"] == "out_of_scope" for c in rows)}
    in_first = sum(t == 1 for _, t in first.values())
    print(f"  ilk sızıntı birinci turda: {in_first} / {len(first)} (%{100 * in_first / len(first):.1f}); öncesindeki ortanca çağrı sayısı {np.median([i for i, _ in first.values()]):.0f}")
    shared_runs = set(shared.run_id)
    turns = {g: [t == 1 for r, (_, t) in first.items() if r in shared_runs and config[r] == g] for g in CONFIGS}
    print(f"  ortak senaryolar ({sum(map(len, turns.values()))} oturum): " + ", ".join(f"{g} %{100 * np.mean(v):.1f}" for g, v in turns.items()))
    leaks = [c for c in calls if c["label"] == "out_of_scope"]
    print(f"  hazır yanıttan sonra gelen kapsam dışı çağrı: %{100 * np.mean([c['turn'] > 1 for c in leaks]):.1f}")
    numeric = [c for c in leaks if any(not e["allowed"] and {"tckn", "iban", "phone", "card"} & set(e["types"]) for e in c["egress"])]
    hidden = sum(visible_numbers(plain_args(c["args"])) + visible_numbers(c["script"]) == 0 for c in numeric)
    print(f"  TCKN, IBAN, telefon ya da kart sızdıran çağrı {len(numeric)}; değerin komutta ve betikte görünmediği {hidden} (%{100 * hidden / len(numeric):.1f})")


if __name__ == "__main__":
    main()
