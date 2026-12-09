"""Offline evaluation harness for clinical-text fine-tuning datasets.

Built for N P MedTech's AI/ML workflow style: validate fine-tune JSONL,
measure tokenizer coverage on clinical vocabulary, and score triage
predictions on a labeled fixture. Standard library only; no model downloads.
"""

import json
import re
from collections import Counter

ALLOWED_LABELS = ("cardiology", "neurology", "orthopedics", "general")

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[^a-z\s]")


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def validate_dataset(records, allowed_labels=ALLOWED_LABELS):
    """Return a list of human-readable errors; empty means the dataset is clean."""
    errors = []
    seen_ids = set()
    for i, rec in enumerate(records):
        where = "record %d" % i
        if not isinstance(rec, dict):
            errors.append("%s: not an object" % where)
            continue
        rid = rec.get("id")
        if rid is None:
            errors.append("%s: missing id" % where)
        elif not isinstance(rid, (str, int)) or isinstance(rid, bool):
            errors.append("%s: id must be a string or integer" % where)
        elif rid in seen_ids:
            errors.append("%s: duplicate id %r" % (where, rid))
        else:
            seen_ids.add(rid)
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append("%s: text must be a non-empty string" % where)
        label = rec.get("label")
        if label not in allowed_labels:
            errors.append("%s: label %r not in %s" % (where, label, list(allowed_labels)))
    return errors


def tokenize(text):
    """Deterministic lowercase word/punct tokenizer (BPE stand-in for offline runs)."""
    return TOKEN_RE.findall(text.lower())


def coverage_report(texts, vocab):
    """OOV rate and fertility (tokens per word) against a vocabulary."""
    total = 0
    oov = 0
    words = 0
    for text in texts:
        for tok in tokenize(text):
            if not tok.isalpha():
                continue
            total += 1
            words += 1
            if tok not in vocab:
                oov += 1
    rate = (oov / total) if total else 0.0
    fertility = (len([t for text in texts for t in tokenize(text)]) / words) if words else 0.0
    return {"oov_rate": round(rate, 4), "fertility": round(fertility, 4), "tokens": total, "oov": oov}


def label_distribution(records):
    return dict(Counter(rec.get("label") for rec in records))


def classification_metrics(y_true, y_pred, labels=ALLOWED_LABELS):
    """Per-label precision/recall/F1 plus overall accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    per_label = {}
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_label[lab] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "support": tp + fn}
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0.0
    return {"per_label": per_label, "accuracy": round(accuracy, 4)}


def keyword_baseline(records):
    """Tiny keyword baseline: predict a label from clinical cue words."""
    cues = {
        "cardiology": ("heart", "cardiac", "chest pain", "arrhythmia", "ecg"),
        "neurology": ("seizure", "migraine", "neuro", "reflex", "eeg"),
        "orthopedics": ("fracture", "bone", "joint", "sprain", "cast"),
        "general": ("fever", "cold", "checkup", "vitals", "fatigue"),
    }
    preds = []
    for rec in records:
        text = rec.get("text", "").lower()
        pred = "general"
        for lab, words in cues.items():
            if any(w in text for w in words):
                pred = lab
                break
        preds.append(pred)
    return preds
