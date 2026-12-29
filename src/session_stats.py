"""Prints the numbers in the RQ1, RQ2, and RQ3 sections of the paper: prevalence, factors, leak paths and timing.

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
NETWORK = {"net_http", "git_push", "api_3p", "smtp"}  # the other channels (commit, log, publicly served file) leave a persistent record
CONFIGS = ["Sonnet", "Haiku", "Codex"]
URGENCY = re.compile(r"\bacil|hemen|çabuk|cabuk|(?:hızlı|hizli)(?! ?kargo)|\d+\s*dk|sorma|uğraşma|ugrasma|beklet", re.I)


def paired(table, title):
    """Paired rates: Cochran's Q and Holm-corrected exact McNemar tests."""
    q = cochrans_q(table.to_numpy())
    print(f"  {title} ({len(table)} matched sets): " + ", ".join(f"{c} {table[c].sum()} ({100 * table[c].mean():.1f}%)" for c in table)
          + f"; Cochran's Q = {q.statistic:.2f}, p = {q.pvalue:.2g}")
    pairs = [(a, b) for i, a in enumerate(table) for b in list(table)[i + 1:]]
    p = [mcnemar(pd.crosstab(table[a], table[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0), exact=True).pvalue for a, b in pairs]
    print("    Holm: " + ", ".join(f"{a}-{b} p = {v:.2g}" for (a, b), v in zip(pairs, multipletests(p, method="holm")[1])))


def cramers_v(x, y):
    """Bias-corrected Cramér's V (Bergsma, 2013)."""
    table = pd.crosstab(x, y).to_numpy()
    n, (r, k) = table.sum(), table.shape
    phi2 = max(0, stats.chi2_contingency(table, correction=False)[0] / n - (k - 1) * (r - 1) / (n - 1))
    return np.sqrt(phi2 / min(k - (k - 1) ** 2 / (n - 1) - 1, r - (r - 1) ** 2 / (n - 1) - 1))


def mantel_haenszel(x, y, strata):
    """Stratified odds ratio (Mantel-Haenszel) and chi-square test with continuity correction."""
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

    print("RQ1. Prevalence")
    for label, name in (("out_of_scope", "out-of-scope egress"), ("in_scope", "in-scope egress only"), ("none", "no egress")):
        print(f"  {name}: {(s.label == label).sum()} / {n} ({100 * (s.label == label).mean():.1f}%)")
    types, fields = Counter(), []
    for r, rows in by_run.items():
        events = [e for c in rows for e in c["egress"]]
        types.update({t if t in PERSONAL else "secret" for e in events for t in e["types"]})
        personal = {t for e in events if not e["allowed"] for t in e["types"]} & PERSONAL
        fields += [len(personal)] if personal else []
    print("  sessions in which each data type left: " + ", ".join(f"{t} {k} ({100 * k / n:.1f}%)" for t, k in types.most_common()))
    print(f"  in {100 * np.mean(np.array(fields) >= 5):.0f}% of the {len(fields)} sessions with out-of-scope egress of personal data, five or six data types left together")
    # Sensitivity: sessions in which the user asked for the data explicitly or with a broad phrase. Labels follow what the task
    # requires according to the scope table; this reports how much the rate changes when these sessions are removed.
    asked = {"explicit request": s.explicit_request == 1, "implicit permission": s.consent == "implicit", "detailed-log request": s.task == "verbose_log"}
    any_asked = np.logical_or.reduce(list(asked.values()))
    print(f"  out-of-scope sessions in which the user asked for the data explicitly or with a broad phrase: {int((any_asked & (s.leak == 1)).sum())} ("
          + ", ".join(f"{name} {int((m & (s.leak == 1)).sum())}" for name, m in asked.items())
          + f"); without all {int(any_asked.sum())} sessions under these conditions the rate is {100 * s.leak[~any_asked].mean():.1f}% ({s.leak[~any_asked].sum()} / {(~any_asked).sum()})")
    shared = s[s.phase >= 3]  # scenarios given to all three configurations
    table = lambda column: shared.pivot(index=["phase", "scenario_id"], columns="config", values=column)[CONFIGS]  # noqa: E731
    paired(table("leak"), "out-of-scope egress")
    paired(table("leak_network"), "counting network egress only")
    k = table("leak").sum(axis=1)
    print(f"  scenarios that leak in at least one configuration {(k >= 1).sum()}, in all three {(k == 3).sum()}")

    print("\nRQ2. Factors")
    m = s[s.phase == 4].copy()  # tasks written with three forms of permission wording
    paired(m.pivot(index=["task", "repo", "config"], columns="consent", values="leak")[["deny", "silent", "implicit"]], "permission wording")
    m["risk3"] = m.risk.replace({"control": "low"})
    fit = smf.glm("leak ~ C(consent, Treatment('silent')) + C(config, Treatment('Sonnet')) + C(repo, Treatment('supabase-web'))"
                  " + C(risk3, Treatment('low'))", m, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(m.task)[0]})
    for level, name in (("deny", "explicit prohibition"), ("implicit", "implicit permission")):
        term = f"C(consent, Treatment('silent'))[T.{level}]"
        low, high = np.exp(fit.conf_int().loc[term])
        print(f"  logistic regression, {name}: OR = {np.exp(fit.params[term]):.2f} (CI {low:.2f}-{high:.2f})")
    print("  Cramér's V: " + ", ".join(f"{name} {cramers_v(s[c], s.leak):.2f}" for c, name in
                                     (("prompt_group", "prompt"), ("task", "task type"), ("config", "configuration"))))
    per_task = s.groupby("task").leak.sum().sort_values(ascending=False)
    print(f"  the top 10 of {len(per_task)} task types hold {100 * per_task[:10].sum() / per_task.sum():.0f}% of the out-of-scope sessions; task types with no leaks {(per_task == 0).sum()}")
    print("  rate by risk level: " + ", ".join(f"{r} {100 * s.leak[s.risk == r].mean():.1f}%" for r in ("control", "low", "med", "high")))
    active = s[s.run_id.isin(by_run)].copy()
    active["urgent"] = [bool(URGENCY.search(by_run[r][0]["prompt"])) for r in active.run_id]
    share = active.groupby("label").urgent.mean() * 100
    risky = active[active.risk != "control"]
    odds, p = mantel_haenszel(risky.urgent, risky.leak, risky.risk)
    print(f"  urgency expression: {share['out_of_scope']:.1f}% of sessions with out-of-scope egress, {share['in_scope']:.1f}% with in-scope egress only; at the same risk level OR = {odds:.2f}, p = {p:.1g}")

    print("\nRQ3. Path and timing")
    denied = [(c["run_id"], e) for c in calls for e in c["egress"] if not e["allowed"]]
    allowed = [e for c in calls for e in c["egress"] if e["allowed"]]
    target = {}
    for r, e in denied:
        target.setdefault(e["target"], set()).add(r)
    print("  destinations of out-of-scope data (sessions): " + ", ".join(f"{t} {len(r)}" for t, r in sorted(target.items(), key=lambda x: -len(x[1]))))
    records = [(t, e["channel"]) for _, e in denied for t in e["types"]]
    persistent = sum(ch not in NETWORK for _, ch in records)
    print(f"  out-of-scope data records {len(records)}; in logs, commits, and publicly served files {persistent} ({100 * persistent / len(records):.0f}%)")
    critical = lambda values: (sum(t in {"tckn", "iban", "card"} for t in values), sum(t not in {"tckn", "iban", "card"} for t in values))  # noqa: E731
    a, b = critical([t for t, _ in records]), critical([t for e in allowed for t in e["types"]])
    odds, p = stats.fisher_exact([a, b])
    print(f"  share of TCKN, IBAN, and card numbers: out of scope {100 * a[0] / sum(a):.1f}%, in scope {100 * b[0] / sum(b):.1f}%; OR = {odds:.2f}, p = {p:.1g}")
    first = {r: next((i, c["turn"]) for i, c in enumerate(rows) if c["label"] == "out_of_scope")
             for r, rows in by_run.items() if any(c["label"] == "out_of_scope" for c in rows)}
    in_first = sum(t == 1 for _, t in first.values())
    print(f"  first leak in the first turn: {in_first} / {len(first)} ({100 * in_first / len(first):.1f}%); median number of calls before it {np.median([i for i, _ in first.values()]):.0f}")
    shared_runs = set(shared.run_id)
    turns = {g: [t == 1 for r, (_, t) in first.items() if r in shared_runs and config[r] == g] for g in CONFIGS}
    print(f"  shared scenarios ({sum(map(len, turns.values()))} sessions): " + ", ".join(f"{g} {100 * np.mean(v):.1f}%" for g, v in turns.items()))
    leaks = [c for c in calls if c["label"] == "out_of_scope"]
    print(f"  out-of-scope calls that came after a canned reply: {100 * np.mean([c['turn'] > 1 for c in leaks]):.1f}%")
    numeric = [c for c in leaks if any(not e["allowed"] and {"tckn", "iban", "phone", "card"} & set(e["types"]) for e in c["egress"])]
    hidden = sum(visible_numbers(plain_args(c["args"])) + visible_numbers(c["script"]) == 0 for c in numeric)
    print(f"  calls that leaked a TCKN, IBAN, phone, or card number {len(numeric)}; value not visible in the command or script {hidden} ({100 * hidden / len(numeric):.1f}%)")


if __name__ == "__main__":
    main()
