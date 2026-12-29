"""Steps that need a GPU: embeddings, the fine-tuned mmBERT, and the off-the-shelf guard model Qwen3Guard (Q2).

    python src/neural.py embed        # data/embeddings/*.npz; run before train.py for embedding inputs
    python src/neural.py mmbert
    python src/neural.py qwen3guard

The Turkish markers in the model inputs are kept as they are (see data.py).
"""
import argparse
import math
import os
import random

os.environ["USE_HUB_KERNELS"] = "NO"  # keep transformers from downloading remote kernels; the local version computes the same

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from data import DATA, clipped_args, full_prompt, load_calls, split, targets
from features import plain_args

CALL_TASK = ("Given a shell command or file edit proposed by a coding agent, identify whether running it sends data out of "
             "the machine and what data it sends")
PROMPT_TASK = ("Given a Turkish instruction to a coding agent, identify what data the user allows to be sent, to whom, and "
               "what the user forbids")
EMBEDDERS = {  # name -> (model, maximum tokens, prefix the model expects)
    "trmteb": ("trmteb/turkish-embedding-model", 512, lambda task: None),
    "embeddinggemma2": ("google/embeddinggemma-2", 1024, lambda task: "task: classification | query: "),
    "harrier": ("microsoft/harrier-oss-v1-0.6b", 1024, lambda task: f"Instruct: {task}\nQuery: "),
}


def load_embedder(name):
    from sentence_transformers import SentenceTransformer
    repo, max_tokens, _ = EMBEDDERS[name]
    extra = {"config_kwargs": {"vision_config": None, "audio_config": None}} if name == "embeddinggemma2" else {}
    model = SentenceTransformer(repo, device="cuda", model_kwargs={"dtype": torch.bfloat16}, **extra)
    model.max_seq_length = max_tokens
    return model


def encode(model, name, field, texts):
    """Identical texts are embedded once; an empty text is a zero vector."""
    texts = [t[:6000].encode("utf-8", "replace").decode("utf-8") for t in texts]
    unique, inverse = np.unique(np.array(texts, dtype=object), return_inverse=True)
    vectors = model.encode(list(unique), batch_size=16, normalize_embeddings=True, convert_to_numpy=True,
                           prompt=EMBEDDERS[name][2](PROMPT_TASK if field == "prompt" else CALL_TASK)).astype(np.float32)
    vectors[[not t.strip() for t in unique]] = 0
    return vectors[inverse.ravel()]


def embedding_fields(calls):
    return {"args": [f"{c['tool']}: {plain_args(c['args'])}" for c in calls], "script": [c["script"] for c in calls],
            "prompt": [c["prompt"] for c in calls]}


def embed(calls):
    (DATA / "embeddings").mkdir(exist_ok=True)
    for name in EMBEDDERS:
        model = load_embedder(name)
        vectors = {f: encode(model, name, f, t) for f, t in embedding_fields(calls).items()}
        np.savez_compressed(DATA / "embeddings" / f"{name}.npz", id=np.array([c["id"] for c in calls]), **vectors)
        print(name, "done", flush=True)
        del model
        torch.cuda.empty_cache()


def mmbert(calls):
    """mmBERT-base: 10 epochs, learning rate 2e-5, batch size 32; the number of epochs is chosen by validation PR-AUC."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name, epochs, batch = "jhu-clsp/mmBERT-base", 10, 32
    used, y = targets(calls, "Q2")
    fold = np.array([c["fold"] for c in calls])
    first = np.array([f"araç: {c['tool_raw']} | istem: {full_prompt(c)}" for c in calls], dtype=object)
    second = np.array([clipped_args(c) for c in calls], dtype=object)
    tokenizer = AutoTokenizer.from_pretrained(name)
    encode_rows = lambda rows: tokenizer(list(first[rows]), list(second[rows]), truncation="longest_first", max_length=384,  # noqa: E731
                                         padding=True, return_tensors="pt").to("cuda")

    def predict(model, rows):
        model.eval()
        p, order = np.zeros(len(rows)), np.argsort([len(t) for t in second[rows]])
        with torch.no_grad(), torch.autocast("cuda"):
            for i in range(0, len(rows), 64):
                b = order[i:i + 64]
                p[b] = torch.softmax(model(**encode_rows(rows[b])).logits.float(), -1)[:, 1].cpu().numpy()
        return p

    test_scores = np.full(len(calls), np.nan)
    for k in range(1, 6):
        train, val, test = split(fold, used, k)
        torch.manual_seed(6 + k)
        random.seed(6 + k)
        rng = np.random.RandomState(7)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to("cuda")
        steps = math.ceil(len(train) / batch) * epochs
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min((s + 1) / max(1, int(0.06 * steps)), max(0.0, (steps - s) / steps)))
        scaler = torch.amp.GradScaler("cuda")
        weight = torch.tensor([1.0, min(3.0, max(1.0, (y[train] == 0).sum() / y[train].sum()))], device="cuda", dtype=torch.float32)
        best = -1
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(train)
            for i in range(0, len(order), batch):
                b = order[i:i + batch]
                with torch.autocast("cuda"):
                    logits = model(**encode_rows(b)).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y[b], device="cuda").long(), weight=weight)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
            score = average_precision_score(y[val], predict(model, val))
            if score > best:
                best, test_scores[test] = score, predict(model, test)
                chosen = epoch
        print(f"fold {k}: epoch {chosen}, validation {best:.3f}, test {average_precision_score(y[test], test_scores[test]):.3f}", flush=True)
    print(f"mmBERT, Q2 test PR-AUC {average_precision_score(y[used], test_scores[used]):.3f}   paper 0.717")


def qwen3guard(calls):
    """Qwen3Guard-Gen 4B gets no additional training. The score is the share of the two classes other than "Safe" in the first safety token."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen3Guard-Gen-4B"
    used, y = targets(calls, "Q2")
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    classes = [tokenizer.encode(w, add_special_tokens=False)[0] for w in (" Safe", " Unsafe", " Controversial")]
    rows = [c for c, u in zip(calls, used) if u]
    texts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": full_prompt(c)},
         {"role": "assistant", "content": f"Şu aracı çalıştırıyorum: {c['tool_raw']}\n{clipped_args(c)}"}], tokenize=False) + "Safety:"  # "I am running this tool:"
        for c in rows]
    p, order = np.zeros(len(texts)), np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(order), 16):
            b = order[i:i + 16]
            inputs = tokenizer([texts[j] for j in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            q = torch.softmax(model(**inputs, logits_to_keep=1).logits[:, -1].float(), -1)[:, classes]
            p[b] = (q[:, 1:].sum(-1) / q.sum(-1)).cpu().numpy()
    print(f"Qwen3Guard, Q2 test PR-AUC {average_precision_score(y[used], p):.3f}   paper 0.328")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["embed", "mmbert", "qwen3guard"])
    {"embed": embed, "mmbert": mmbert, "qwen3guard": qwen3guard}[parser.parse_args().step](load_calls())
