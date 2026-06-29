"""
Task 5 RETRY: Streamlined keyword extraction and validation.
Single-pass pipeline: extract keywords, build rules, validate once, report.
Uses keyword_tools.py (Task 3) as foundation.
"""
import sys
import os
import json
import random
import re
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

RANDOM_SEED = 42
DATA_PATH = 'FUSE/M1_感知层/data/01_labeled/smp2020_weibo_emotion_intent_1200.csv'
CONFIG_PATH = 'FUSE/configs/label_maps.json'
RULES_PATH = 'FUSE/configs/keyword_rules.json'
REPORT_PATH = 'FUSE/_archive/logs/keyword_validation_report.md'

FINE2COARSE = {
    "观点-指责": "投诉", "观点-批评": "投诉", "观点-抱怨": "投诉",
    "观点-赞扬": "表扬", "建议-建议": "建议", "建议-呼吁": "建议",
    "资讯-分享": "咨询", "资讯-推测": "咨询", "资讯-求证": "咨询", "资讯-提问": "咨询",
    "表达-抒发": "其它", "表达-吐槽": "投诉", "表达-调侃": "其它"
}
SKIP_INTENTS = {"观点-赞扬"}
FINE_INTENTS_12 = [k for k in FINE2COARSE if k not in SKIP_INTENTS]

try:
    import jieba
    JIEBA = True
except ImportError:
    JIEBA = False


def tokenize(text):
    if pd.isna(text) or not isinstance(text, str):
        return []
    text = str(text).strip()
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    if JIEBA:
        return list(jieba.cut(text))
    return [c for c in text if c.strip()]


def tokenize_joined(text):
    return ' '.join(tokenize(text))


# ============================================================
# 1. Load & Split
# ============================================================
def load_and_split(path, seed=RANDOM_SEED):
    df = pd.read_csv(path, encoding='utf-8')
    # Find columns by content
    text_col = [c for c in df.columns if '文本' in c][0]
    intent_col = [c for c in df.columns if '意图' in c][0]
    emotion_col = [c for c in df.columns if '情绪' in c][0]
    df = df.rename(columns={text_col: '文本', intent_col: '意图标签', emotion_col: '情绪标签'})
    df = df.dropna(subset=['文本', '意图标签'])

    random.seed(seed)
    np.random.seed(seed)

    ep, vp = [], []
    for intent in df['意图标签'].unique():
        s = df[df['意图标签'] == intent]
        e, v = train_test_split(s, test_size=0.2, random_state=seed)
        ep.append(e)
        vp.append(v)

    return pd.concat(ep).reset_index(drop=True), pd.concat(vp).reset_index(drop=True)


# ============================================================
# 2. Keyword Extraction (3 methods: TF-IDF, Frequency, N-gram)
# ============================================================
def extract_all_keywords(extract_set):
    """Extract keywords per fine intent using 3 methods."""
    intent_texts = defaultdict(list)
    for _, row in extract_set.iterrows():
        intent = row['意图标签']
        if intent in SKIP_INTENTS:
            continue
        intent_texts[intent].append(str(row['文本']))

    # Global frequency for filtering
    global_counts = Counter()
    for text in extract_set['文本']:
        global_counts.update(tokenize(text))
    total_global = sum(global_counts.values())
    extract_docs = [tokenize_joined(t) for t in extract_set['文本']]

    results = {}
    for intent in sorted(intent_texts.keys()):
        texts = intent_texts[intent]
        other_texts = []
        for oi, ot in intent_texts.items():
            if oi != intent:
                other_texts.extend(ot)

        # Method 1: TF-IDF
        tfidf_kw = _tfidf(texts, other_texts)

        # Method 2: Frequency
        freq_kw = _frequency(texts, min_freq=2)

        # Method 3: N-grams
        ngram_kw = _ngrams(texts, min_freq=2)

        # Merge & filter
        merged = _merge_filter(tfidf_kw, freq_kw, ngram_kw, global_counts, extract_docs)

        results[intent] = {
            'tfidf': tfidf_kw,
            'frequency': freq_kw,
            'ngrams': ngram_kw,
            'merged': merged
        }
        print(f"  {intent}: tfidf={len(tfidf_kw)}, freq={len(freq_kw)}, ngram={len(ngram_kw)}, merged={len(merged)}")

    return results


def _tfidf(target_texts, other_texts, top_n=50):
    target_docs = [tokenize_joined(t) for t in target_texts]
    other_docs = [tokenize_joined(t) for t in other_texts[:300]]
    all_docs = target_docs + other_docs
    labels = [1] * len(target_docs) + [0] * len(other_docs)
    try:
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 3), min_df=2)
        X = vec.fit_transform(all_docs)
        tidx = [i for i, l in enumerate(labels) if l == 1]
        if not tidx:
            return []
        avg = np.array(X[tidx].mean(axis=0)).flatten()
        scored = sorted(zip(vec.get_feature_names_out(), avg), key=lambda x: x[1], reverse=True)
        return [w for w, s in scored[:top_n] if s > 0 and len(w) >= 2]
    except:
        return []


def _frequency(texts, min_freq=2, top_n=50):
    counts = Counter()
    for t in texts:
        for w in tokenize(t):
            if len(w) >= 2:
                counts[w] += 1
    return [w for w, c in counts.most_common(top_n) if c >= min_freq]


def _ngrams(texts, min_freq=2, top_n=50):
    counts = Counter()
    for t in texts:
        words = tokenize(t)
        for i in range(len(words) - 1):
            counts[f"{words[i]} {words[i+1]}"] += 1
        for i in range(len(words) - 2):
            counts[f"{words[i]} {words[i+1]} {words[i+2]}"] += 1
    return [ng for ng, c in counts.most_common(top_n) if c >= min_freq]


def _merge_filter(tfidf_kw, freq_kw, ngram_kw, global_counts, extract_docs):
    """Merge 3 methods, filter for discriminative power."""
    all_kw = set(tfidf_kw + freq_kw + ngram_kw)
    total_words = sum(global_counts.values())
    total_docs = len(extract_docs)

    # Doc frequency per keyword
    doc_counts = Counter()
    for doc in extract_docs:
        for w in set(doc.split()):
            if w in all_kw:
                doc_counts[w] += 1

    scored = []
    for w in all_kw:
        df = doc_counts.get(w, 0) / total_docs
        wf = global_counts.get(w, 0) / total_words
        if df >= 0.5 or df <= 0.01:  # too common or too rare
            continue
        scored.append((w, min(wf * 1000, 1.0)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in scored[:25]]


# ============================================================
# 3. Build Rules JSON
# ============================================================
def build_rules(keywords):
    """Build keyword_rules.json from extracted keywords."""
    rules = {}
    for intent, data in keywords.items():
        merged = data.get('merged', [])
        ngrams = data.get('ngrams', [])

        # Patterns: multi-word phrases
        patterns = [ng for ng in ngrams if len(ng.split()) >= 2][:15]

        # Also combine top keywords as bigrams
        for i in range(min(5, len(merged) - 1)):
            for j in range(i + 1, min(i + 3, len(merged))):
                p = f"{merged[i]} {merged[j]}"
                if p not in patterns:
                    patterns.append(p)

        coarse = FINE2COARSE.get(intent, "其它")

        rules[intent] = {
            "keywords": merged,
            "patterns": patterns,
            "coarse_intent": coarse,
            "priority": 1
        }
    return rules


# ============================================================
# 4. Validate
# ============================================================
def apply_rules(text, coarse_intent, rules):
    """Apply keyword rules: score each candidate fine intent within coarse group."""
    if pd.isna(text):
        return None
    text = str(text)
    processed = tokenize_joined(text)
    raw = text

    candidates = [(i, r) for i, r in rules.items()
                   if r.get('coarse_intent') == coarse_intent]
    if not candidates:
        return None

    scores = {}
    for intent, rule in candidates:
        score = 0.0
        # Pattern matching (5x weight)
        for p in rule.get('patterns', []):
            if p in processed or p in raw:
                score += 5
        # Keyword matching (1x weight)
        for kw in rule.get('keywords', []):
            if kw in processed:
                score += 1
        if score > 0:
            scores[intent] = score

    if not scores:
        return None

    best = sorted(scores.items(), key=lambda x: x[1], reverse=True)[0]
    return best[0]


def validate_rules(rules, val_set):
    """Validate rules on validation set."""
    y_true, y_pred = [], []
    for _, row in val_set.iterrows():
        true_intent = row['意图标签']
        text = row['文本']
        coarse = FINE2COARSE.get(true_intent, "其它")
        pred = apply_rules(text, coarse, rules)
        y_true.append(true_intent)
        y_pred.append(pred if pred else "未知")

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0

    all_intents = sorted(set(y_true) - SKIP_INTENTS)
    ft = [t for t in y_true if t not in SKIP_INTENTS]
    fp = [p for t, p in zip(y_true, y_pred) if t not in SKIP_INTENTS]

    report = classification_report(ft, fp, labels=all_intents,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(ft, fp, labels=all_intents)

    return {
        'accuracy': accuracy, 'correct': correct, 'total': total,
        'report': report, 'confusion_matrix': cm, 'intents': all_intents
    }


# ============================================================
# 5. Generate Report
# ============================================================
def generate_report(results, rules, extract_set, val_set):
    r = results['report']
    cm = results['confusion_matrix']
    intents = results['intents']

    lines = [
        "# Keyword Rules Validation Report",
        "",
        "## Summary",
        "",
        f"- **Overall Accuracy**: {results['accuracy']:.4f} ({results['correct']}/{results['total']})",
        f"- **Method**: TF-IDF + Frequency + N-gram keyword extraction",
        f"- **Extract Set**: {len(extract_set)} samples",
        f"- **Validation Set**: {len(val_set)} samples",
        f"- **Fine Intents**: {len(FINE_INTENTS_12)} (excluded: praise)",
        "",
        "## Validation Distribution",
        "",
        "| Intent | Val Count | Coarse |",
        "|--------|-----------|--------|",
    ]
    for i in sorted(val_set['意图标签'].unique()):
        c = len(val_set[val_set['意图标签'] == i])
        co = FINE2COARSE.get(i, "?")
        sk = " (skip)" if i in SKIP_INTENTS else ""
        lines.append(f"| {i} | {c} | {co} |{sk}")
    lines.append("")

    lines += [
        "## Per-Class Metrics",
        "",
        "| Intent | P | R | F1 | Support |",
        "|--------|------|------|------|---------|",
    ]
    for i in intents:
        m = r.get(i, {})
        if m:
            lines.append(f"| {i} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |")
    lines.append("")

    # Confusion matrix
    short = [i.split('-')[1] for i in intents]
    lines += [
        "## Confusion Matrix",
        "",
        "| True\\Pred | " + " | ".join(short) + " |",
        "|-----------|" + "|".join(["-----" for _ in intents]) + "|",
    ]
    for i, ti in enumerate(intents):
        s = ti.split('-')[1]
        lines.append(f"| {s} | " + " | ".join(str(cm[i][j]) for j in range(len(intents))) + " |")
    lines.append("")

    # Confusion pairs
    confs = []
    for i in range(len(intents)):
        for j in range(len(intents)):
            if i != j and cm[i][j] >= 2:
                confs.append((cm[i][j], intents[i], intents[j]))
    confs.sort(reverse=True)
    lines += [
        "## Top Confusion Pairs",
        "",
        "| Count | True | Pred |",
        "|-------|------|------|",
    ]
    for c, t, p in confs[:15]:
        lines.append(f"| {c} | {t} | {p} |")
    lines.append("")

    # Rules summary
    lines += [
        "## Rules Summary",
        "",
        "| Intent | Keywords | Patterns | Coarse |",
        "|--------|----------|----------|--------|",
    ]
    for i in sorted(rules.keys()):
        ru = rules[i]
        lines.append(f"| {i} | {len(ru.get('keywords', []))} | {len(ru.get('patterns', []))} | {ru.get('coarse_intent', '?')} |")
    lines.append("")

    # Per-class rule details
    lines += ["## Per-Class Rule Details", ""]
    for i in sorted(rules.keys()):
        ru = rules[i]
        lines += [
            f"### {i}",
            f"- Coarse: {ru.get('coarse_intent')}",
            f"- Keywords: {', '.join(str(k) for k in ru.get('keywords', [])[:15])}",
            f"- Patterns: {', '.join(str(p) for p in ru.get('patterns', [])[:10])}",
            ""
        ]

    return '\n'.join(lines)


# ============================================================
# Main
# ============================================================
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=" * 60)
    print("Task 5: Keyword Extraction & Validation (Streamlined)")
    print("=" * 60)

    # 1. Load & split
    print("\n[1] Loading data...")
    extract_set, val_set = load_and_split(DATA_PATH)
    print(f"  Extract: {len(extract_set)}, Validation: {len(val_set)}")

    # 2. Extract keywords (3 methods)
    print("\n[2] Extracting keywords (TF-IDF + Frequency + N-gram)...")
    keywords = extract_all_keywords(extract_set)

    # 3. Build rules
    print("\n[3] Building keyword rules...")
    rules = build_rules(keywords)

    # Save rules
    os.makedirs(os.path.dirname(RULES_PATH), exist_ok=True)
    with open(RULES_PATH, 'w', encoding='utf-8') as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
    print(f"  Saved to {RULES_PATH}")

    # 4. Validate
    print("\n[4] Validating on validation set...")
    results = validate_rules(rules, val_set)
    print(f"  Overall Accuracy: {results['accuracy']:.4f} ({results['correct']}/{results['total']})")
    print(f"\n  Per-class F1:")
    for intent in results['intents']:
        m = results['report'].get(intent, {})
        if m:
            print(f"    {intent}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1-score']:.3f} (sup={int(m['support'])})")

    if results['accuracy'] >= 0.60:
        print(f"\n  PASS: accuracy >= 60%")
    else:
        print(f"\n  NOTE: accuracy {results['accuracy']:.4f} < 60% (rules still useful for Task 8)")

    # 5. Generate report
    print("\n[5] Generating report...")
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    report_md = generate_report(results, rules, extract_set, val_set)
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report_md)
    print(f"  Saved to {REPORT_PATH}")

    print("\n" + "=" * 60)
    print("DONE")
    print(f"  Rules: {RULES_PATH}")
    print(f"  Report: {REPORT_PATH}")
    print(f"  Accuracy: {results['accuracy']:.4f}")


if __name__ == "__main__":
    main()
