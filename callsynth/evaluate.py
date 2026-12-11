"""Quality, diversity, duplicate and intent-consistency evaluation."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .schema import Conversation

PII_PATTERNS = {
    "phone": re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "real_email": re.compile(r"[\w.+-]+@(?!example\.com)[\w-]+\.[\w.]+"),
}


# ---------------- structural validation ----------------
def structural_issues(c: Conversation) -> List[str]:
    issues = []
    if len(c.turns) < 4:
        issues.append("too_few_turns")
    if c.turns and c.turns[0].speaker != "agent":
        issues.append("does_not_start_with_agent")
    if any(a.speaker == b.speaker for a, b in zip(c.turns, c.turns[1:])):
        issues.append("speakers_not_alternating")
    if any(len(t.text.strip()) < 2 for t in c.turns):
        issues.append("empty_turn")
    if not any(t.speaker == "customer" for t in c.turns):
        issues.append("no_customer_turn")
    text = c.full_text()
    for name, pat in PII_PATTERNS.items():
        if pat.search(text):
            issues.append(f"possible_pii_{name}")
    if "_" in c.intent and c.intent in text.lower():  # raw snake_case label (e.g. "password_reset") in dialogue
        issues.append("intent_label_leaked")
    return issues


# ---------------- diversity ----------------
def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z']+", text.lower())


def distinct_n(texts: List[str], n: int) -> float:
    grams, total = set(), 0
    for t in texts:
        toks = _tokens(t)
        for i in range(len(toks) - n + 1):
            grams.add(tuple(toks[i:i + n]))
            total += 1
    return round(len(grams) / total, 4) if total else 0.0


def intra_intent_similarity(convs: List[Conversation]) -> Dict[str, float]:
    """Mean pairwise cosine similarity of customer text within each intent (lower = more diverse)."""
    out = {}
    for intent in sorted({c.intent for c in convs}):
        texts = [c.customer_text() for c in convs if c.intent == intent]
        if len(texts) < 2:
            continue
        m = TfidfVectorizer().fit_transform(texts)
        sim = cosine_similarity(m)
        n = len(texts)
        out[intent] = round(float((sim.sum() - n) / (n * (n - 1))), 4)
    return out


# ---------------- duplicates ----------------
def find_duplicates(convs: List[Conversation], near_threshold: float = 0.95):
    """Returns (exact_dup_ids, near_dup_ids). The later item of each pair is flagged."""
    seen, exact = {}, set()
    for c in convs:
        key = re.sub(r"\s+", " ", c.customer_text().lower()).strip()
        if key in seen:
            exact.add(c.conversation_id)
        else:
            seen[key] = c.conversation_id
    near = set()
    if len(convs) > 1:
        m = TfidfVectorizer().fit_transform([c.full_text() for c in convs])
        sim = cosine_similarity(m)
        np.fill_diagonal(sim, 0)
        for i in range(len(convs)):
            if convs[i].conversation_id in exact:
                continue
            for j in range(i):
                if sim[i, j] >= near_threshold and convs[j].conversation_id not in near:
                    near.add(convs[i].conversation_id)
                    break
    return exact, near - exact


# ---------------- intent consistency ----------------
def intent_consistency(convs: List[Conversation], folds: int = 5, suspect_conf: float = 0.6):
    """Cross-validated TF-IDF + LogReg on customer text. Samples the model confidently
    assigns to a DIFFERENT intent are flagged as possibly mislabeled / ambiguous."""
    y = np.array([c.intent for c in convs])
    counts = Counter(y)
    k = min(folds, min(counts.values()))
    if k < 2 or len(counts) < 2:
        return {"accuracy": None, "note": "not enough samples per intent"}, []
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([c.customer_text() for c in convs])
    clf = LogisticRegression(max_iter=2000)
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=42), method="predict_proba")
    classes = np.array(sorted(counts))
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    suspects = [
        {"conversation_id": convs[i].conversation_id, "labeled": y[i], "predicted": pred[i], "confidence": round(float(conf[i]), 3)}
        for i in range(len(convs)) if pred[i] != y[i] and conf[i] >= suspect_conf
    ]
    return {"accuracy": round(float((pred == y).mean()), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_intent_f1": {c: round(report[c]["f1-score"], 3) for c in classes}}, suspects


# ---------------- full evaluation ----------------
def evaluate(convs: List[Conversation], cfg: dict, near_threshold: float = 0.95) -> dict:
    expected_intents = list(cfg["intents"].keys())
    expected_scen = {(i, s["name"]) for i, v in cfg["intents"].items() for s in v["scenarios"]}
    got_scen = {(c.intent, c.scenario) for c in convs}

    issues = {c.conversation_id: structural_issues(c) for c in convs}
    flagged = {k: v for k, v in issues.items() if v}
    issue_counter = Counter(i for v in flagged.values() for i in v)

    cust = [c.customer_text() for c in convs]
    exact, near = find_duplicates(convs, near_threshold)
    cons, suspects = intent_consistency(convs)

    return {
        "total_conversations": len(convs),
        "coverage": {
            "per_intent": dict(Counter(c.intent for c in convs)),
            "missing_intents": [i for i in expected_intents if i not in {c.intent for c in convs}],
            "scenario_coverage": f"{len(got_scen & expected_scen)}/{len(expected_scen)}",
            "per_persona": dict(Counter(c.persona for c in convs)),
            "per_resolution": dict(Counter(c.resolution for c in convs)),
        },
        "structure": {"conversations_with_issues": len(flagged), "issue_counts": dict(issue_counter),
                      "flagged_ids": flagged},
        "diversity": {
            "distinct_1": distinct_n(cust, 1),
            "distinct_2": distinct_n(cust, 2),
            "distinct_3": distinct_n(cust, 3),
            "avg_turns": round(float(np.mean([len(c.turns) for c in convs])), 2),
            "avg_customer_words": round(float(np.mean([len(_tokens(t)) for t in cust])), 1),
            "intra_intent_similarity": intra_intent_similarity(convs),
        },
        "duplicates": {"exact": len(exact), "near": len(near), "near_threshold": near_threshold,
                       "exact_ids": sorted(exact), "near_ids": sorted(near)},
        "intent_consistency": cons,
        "suspected_mislabeled": suspects,
    }


def to_markdown(r: dict) -> str:
    cov, div, dup, con = r["coverage"], r["diversity"], r["duplicates"], r["intent_consistency"]
    L = ["# Transcript Quality & Diversity Report", "", f"Total conversations evaluated: **{r['total_conversations']}**", "",
         "## 1. Intent coverage", "", "| Intent | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(cov["per_intent"].items())]
    L += ["", f"- Missing intents: {cov['missing_intents'] or 'none'}",
          f"- Scenario coverage: {cov['scenario_coverage']}",
          f"- Personas: {cov['per_persona']}", f"- Resolutions: {cov['per_resolution']}", "",
          "## 2. Structural validation", "",
          f"- Conversations with issues: **{r['structure']['conversations_with_issues']}**",
          f"- Issue breakdown: {r['structure']['issue_counts'] or 'none'}", "",
          "## 3. Linguistic diversity (customer turns)", "",
          f"- distinct-1 / distinct-2 / distinct-3: {div['distinct_1']} / {div['distinct_2']} / {div['distinct_3']}",
          f"- Average turns per call: {div['avg_turns']}", f"- Average customer words per call: {div['avg_customer_words']}", "",
          "Mean pairwise similarity within each intent (lower = more varied):", "",
          "| Intent | Similarity |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in div["intra_intent_similarity"].items()]
    L += ["", "## 4. Duplicate / repetition analysis", "",
          f"- Exact duplicates: **{dup['exact']}**",
          f"- Near duplicates (cosine >= {dup['near_threshold']}): **{dup['near']}**", "",
          "## 5. Intent-label consistency (cross-validated TF-IDF + Logistic Regression)", ""]
    if con.get("accuracy") is None:
        L.append(f"- {con.get('note')}")
    else:
        L += [f"- Accuracy: **{con['accuracy']}**, macro-F1: **{con['macro_f1']}**", "",
              "| Intent | F1 |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in con["per_intent_f1"].items()]
    L += ["", f"- Suspected mislabeled / ambiguous samples: **{len(r['suspected_mislabeled'])}**"]
    for s in r["suspected_mislabeled"][:15]:
        L.append(f"  - {s['conversation_id']}: labeled `{s['labeled']}`, predicted `{s['predicted']}` ({s['confidence']})")
    L += ["", "## 6. Notes", "",
          "- Very high consistency can also mean low diversity (templated text). Read this table together with Section 3.",
          "- Review flagged samples manually before using the data for real model training."]
    return "\n".join(L) + "\n"
