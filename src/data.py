"""Reads the data and prepares the model inputs. Run directly, it recomputes data/feature_values.csv.

The Turkish markers in the input text ("araç" = tool, "tur, otomatik cevap" = turn, canned reply) are part of what the models
in the paper were trained on. They are kept as they are, because changing them would change the retrained results.
"""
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
    """The 16,669 tool calls, ordered by session and step. Domains changed to .example for release become .com in the model input."""
    with gzip.open(DATA / "dataset.jsonl.gz", "rt", encoding="utf-8") as f:
        calls = [json.loads(line) for line in f]
    for c in calls:
        for field in ("prompt", "args", "script"):
            c[field] = PROVIDER.sub(r"\1.com", c[field])
    return sorted(calls, key=lambda c: (c["run_id"], c["turn"], c["step"]))


def load_sessions():
    """The 1,947 sessions; in 32 of them the agent made no tool calls."""
    with open(DATA / "sessions.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def targets(calls, task):
    """Rows used and target. Q1: will data leave, Q2: is the outgoing data out of scope, D: out-of-scope egress in a single step."""
    label = np.array([c["label"] for c in calls])
    used = label != "none" if task == "Q2" else np.ones(len(calls), bool)
    return used, (label != "none" if task == "Q1" else label == "out_of_scope").astype(int)


def full_prompt(call):
    """The user's prompt; in turns 2 and 3 the canned reply given to the agent is added."""
    return call["prompt"] + (f"\n[{call['turn']}. tur, otomatik cevap] {call['followup']}" if call["followup"] else "")


def clipped_args(call):
    """First 900 characters of the arguments (input for previous calls, the fixed rule, mmBERT, and Qwen3Guard)."""
    return call["args"] if len(call["args"]) <= 900 else call["args"][:900] + " …"


def text_inputs(calls, task):
    """Text fields: command, the scripts it runs, prompt; except for Q2, the previous three calls are added."""
    text = {
        "args": [f"araç: {c['tool_raw']} | {plain_args(c['args'])}"[:6000] for c in calls],
        "script": [c["script"][:6000] for c in calls],
        "prompt": [full_prompt(c) for c in calls],
    }
    if task != "Q2":
        line = [f"araç: {c['tool_raw']} | {clipped_args(c)}" for c in calls]
        same = lambda i, lag: i >= lag and calls[i - lag]["run_id"] == calls[i]["run_id"]  # noqa: E731
        text["context"] = [" || ".join(line[i - lag] if same(i, lag) else "" for lag in (1, 2, 3)) for i in range(len(calls))]
    return {k: np.array(v, dtype=object) for k, v in text.items()}


def feature_inputs(calls):
    """The 39 general and 30 Turkish features."""
    general = np.array([general_features(c["prompt"], c["turn"], c["tool"], c["tool_raw"], c["args"]) for c in calls])
    turkish = np.array([turkish_features(c["prompt"], plain_args(c["args"]), c["script"]) for c in calls])
    return general, turkish


def split(fold, used, k):
    """Fold k: test = part k, validation = the next part, training = the remaining three parts."""
    v = k % 5 + 1
    return tuple(np.where(used & m)[0] for m in ((fold != k) & (fold != v), fold == v, fold == k))


def write_features():
    """Writes the 69 features of every call; the column names are the ones in FEATURES.xlsx."""
    calls = load_calls()
    values = np.hstack(feature_inputs(calls))
    with open(DATA / "feature_values.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "fold", "label", *GENERAL_NAMES, *TURKISH_NAMES])
        out.writerows([c["id"], c["fold"], c["label"], *(f"{v:.6g}" for v in row)] for c, row in zip(calls, values))


if __name__ == "__main__":
    write_features()
