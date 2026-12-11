"""Clean, balance, split and export the final intent-classification dataset + baseline."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .config import save_json, save_jsonl
from .evaluate import find_duplicates, intent_consistency, structural_issues
from .schema import Conversation


def clean(convs: List[Conversation], near_threshold: float = 0.95, drop_suspects: bool = True):
    log = {"input": len(convs)}
    ok = [c for c in convs if not structural_issues(c)]
    log["dropped_structural"] = len(convs) - len(ok)

    exact, near = find_duplicates(ok, near_threshold)
    ok2 = [c for c in ok if c.conversation_id not in exact | near]
    log["dropped_exact_duplicates"], log["dropped_near_duplicates"] = len(exact), len(near)

    dropped_suspects = 0
    if drop_suspects:
        _, suspects = intent_consistency(ok2)
        bad = {s["conversation_id"] for s in suspects}
        ok2 = [c for c in ok2 if c.conversation_id not in bad]
        dropped_suspects = len(bad)
    log["dropped_suspected_mislabeled"] = dropped_suspects
    log["after_cleaning"] = len(ok2)
    return ok2, log


def balance(convs: List[Conversation], seed: int = 42):
    """Downsample every intent to the size of the smallest intent."""
    counts = Counter(c.intent for c in convs)
    n = min(counts.values())
    out = []
    for intent in sorted(counts):
        group = [c for c in convs if c.intent == intent]
        out += group[:n]  # already shuffled at generation time
    return out


def split(convs: List[Conversation], seed: int = 42, val: float = 0.15, test: float = 0.15):
    ids = [c.conversation_id for c in convs]
    y = [c.intent for c in convs]
    train_ids, tmp_ids, _, y_tmp = train_test_split(ids, y, test_size=val + test, stratify=y, random_state=seed)
    val_ids, test_ids = train_test_split(tmp_ids, test_size=test / (val + test), stratify=y_tmp, random_state=seed)
    m = {i: "train" for i in train_ids} | {i: "val" for i in val_ids} | {i: "test" for i in test_ids}
    return m


def build_dataset(convs: List[Conversation], out_dir, near_threshold=0.95, do_balance=True,
                  drop_suspects=True, seed=42):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned, log = clean(convs, near_threshold, drop_suspects)
    if do_balance:
        cleaned = balance(cleaned, seed)
    log["after_balancing"] = len(cleaned)
    split_map = split(cleaned, seed)

    rows = [{
        "conversation_id": c.conversation_id, "intent": c.intent, "scenario": c.scenario,
        "persona": c.persona, "resolution": c.resolution, "n_turns": len(c.turns),
        "customer_text": c.customer_text(), "transcript": c.transcript(),
        "split": split_map[c.conversation_id], "source": c.source,
    } for c in cleaned]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "callsynth_intent_dataset.csv", index=False)
    for s in ("train", "val", "test"):
        df[df.split == s].to_csv(out_dir / f"{s}.csv", index=False)
    save_jsonl(cleaned, out_dir / "callsynth_conversations.jsonl")

    # baseline intent classifier (shows the dataset is usable for classification experiments)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(tr.customer_text), tr.intent)
    pred = clf.predict(vec.transform(te.customer_text))
    baseline = {
        "model": "TF-IDF (1-2 grams) + Logistic Regression", "train_size": len(tr), "test_size": len(te),
        "accuracy": round(accuracy_score(te.intent, pred), 4),
        "macro_f1": round(f1_score(te.intent, pred, average="macro"), 4),
        "report": classification_report(te.intent, pred, output_dict=True, zero_division=0),
    }
    save_json(baseline, out_dir / "baseline_results.json")

    stats = {
        "cleaning_log": log, "total": len(df),
        "per_intent": df.intent.value_counts().to_dict(), "per_split": df.split.value_counts().to_dict(),
        "per_persona": df.persona.value_counts().to_dict(), "per_resolution": df.resolution.value_counts().to_dict(),
        "avg_turns": round(df.n_turns.mean(), 2),
        "baseline_accuracy": baseline["accuracy"], "baseline_macro_f1": baseline["macro_f1"],
    }
    save_json(stats, out_dir / "dataset_stats.json")
    return df, stats
