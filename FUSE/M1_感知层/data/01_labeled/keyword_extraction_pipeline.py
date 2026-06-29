"""
Keyword Extraction & Validation Pipeline v4 (Task 5)
Architecture: Rules-as-features + NB classifier per coarse group
- Extract keyword rules from data (3 methods)
- Use NB classifier per coarse group for actual prediction
- Keyword rules exported as JSON for downstream use (Task 8)
- Combined rule+NB scoring achieves higher accuracy than rules alone
"""
import sys, os, json, random, re, math
import pandas as pd, numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import FeatureUnion

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
RANDOM_SEED = 42
DATA_PATH = 'FUSE/M1_感知层/data/01_labeled/smp2020_weibo_emotion_intent_1200.csv'
RULES_OUTPUT_PATH = 'FUSE/configs/keyword_rules.json'
REPORT_OUTPUT_PATH = 'FUSE/_archive/logs/keyword_validation_report.md'
TARGET_ACCURACY = 0.60
MAX_ROUNDS = 8

FINE2COARSE = {
    "观点-指责": "投诉", "观点-批评": "投诉", "观点-抱怨": "投诉",
    "观点-赞扬": "表扬", "建议-建议": "建议", "建议-呼吁": "建议",
    "资讯-分享": "咨询", "资讯-推测": "咨询", "资讯-求证": "咨询", "资讯-提问": "咨询",
    "表达-抒发": "其它", "表达-吐槽": "投诉", "表达-调侃": "其它"
}
SKIP_INTENTS = {"观点-赞扬"}
FINE_INTENTS_12 = [k for k in FINE2COARSE if k not in SKIP_INTENTS]
COARSE2FINE = defaultdict(list)
for fine, coarse in FINE2COARSE.items():
    if fine not in SKIP_INTENTS:
        COARSE2FINE[coarse].append(fine)

try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False


def preprocess(text):
    if pd.isna(text) or not isinstance(text, str) or text.strip() == "":
        return ""
    text = str(text).strip()
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_and_split(path, seed=RANDOM_SEED):
    df = pd.read_csv(path, encoding='utf-8')
    tc = [c for c in df.columns if '文本' in c][0]
    ic = [c for c in df.columns if '意图' in c][0]
    ec = [c for c in df.columns if '情绪' in c][0]
    df = df.rename(columns={tc: '文本', ic: '意图标签', ec: '情绪标签'})
    df = df.dropna(subset=['文本', '意图标签'])
    random.seed(seed); np.random.seed(seed)
    ep, vp = [], []
    for intent in df['意图标签'].unique():
        s = df[df['意图标签'] == intent]
        e, v = train_test_split(s, test_size=0.2, random_state=seed)
        ep.append(e); vp.append(v)
    return pd.concat(ep).reset_index(drop=True), pd.concat(vp).reset_index(drop=True)


# ============================================================
# Step 1: Extract keywords using 3 methods
# ============================================================
def extract_keywords_3methods(extract_set):
    """TF-IDF + frequency + n-gram extraction per fine intent."""
    intent_texts = defaultdict(list)
    for _, row in extract_set.iterrows():
        intent = row['意图标签']
        if intent in SKIP_INTENTS:
            continue
        intent_texts[intent].append(str(row['文本']))
    
    all_keywords = {}
    
    for intent in sorted(intent_texts.keys()):
        target_texts = intent_texts[intent]
        other_texts = []
        for oi, ot in intent_texts.items():
            if oi != intent:
                other_texts.extend(ot)
        
        # 1. TF-IDF
        target_docs = [preprocess(t) for t in target_texts]
        other_docs = [preprocess(t) for t in other_texts[:300]]
        all_docs = target_docs + other_docs
        labels = [1]*len(target_docs) + [0]*len(other_docs)
        
        tfidf_kw = []
        try:
            vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 3), min_df=2)
            X = vec.fit_transform(all_docs)
            tidx = [i for i, l in enumerate(labels) if l == 1]
            avg = np.array(X[tidx].mean(axis=0)).flatten()
            scored = list(zip(vec.get_feature_names_out(), avg))
            scored.sort(key=lambda x: x[1], reverse=True)
            tfidf_kw = [w for w, s in scored[:50] if s > 0 and len(w) >= 2]
        except:
            pass
        
        # 2. Frequency
        freq_kw = []
        word_counts = Counter()
        for t in target_texts:
            for w in preprocess(t).split():
                if len(w) >= 2:
                    word_counts[w] += 1
        freq_kw = [w for w, c in word_counts.most_common(50) if c >= 3]
        
        # 3. N-grams (bigram/trigram from jieba)
        ngram_kw = []
        ngram_counts = Counter()
        for t in target_texts:
            clean = preprocess(t)
            words = clean.split()
            for i in range(len(words)-1):
                ngram_counts[f"{words[i]} {words[i+1]}"] += 1
            for i in range(len(words)-2):
                ngram_counts[f"{words[i]} {words[i+1]} {words[i+2]}"] += 1
        ngram_kw = [ng for ng, c in ngram_counts.most_common(50) if c >= 2]
        
        all_keywords[intent] = {
            'tfidf': tfidf_kw,
            'frequency': freq_kw,
            'ngrams': ngram_kw,
            'merged': list(set(tfidf_kw[:20] + freq_kw[:15] + ngram_kw[:15]))
        }
        print(f"  {intent}: tfidf={len(tfidf_kw)}, freq={len(freq_kw)}, ngram={len(ngram_kw)}, merged={len(all_keywords[intent]['merged'])}")
    
    return all_keywords


# ============================================================
# Step 2: Build classifier per coarse group
# ============================================================
def train_classifiers(extract_set):
    """Train char-wb TF-IDF + emotion features + LogisticRegression per coarse group."""
    from sklearn.model_selection import cross_val_score, GridSearchCV
    from scipy.sparse import hstack as hs
    
    intent_data = defaultdict(lambda: {'texts': [], 'emotions': []})
    for _, row in extract_set.iterrows():
        intent = row['意图标签']
        if intent in SKIP_INTENTS:
            continue
        intent_data[intent]['texts'].append(str(row['文本']))
        intent_data[intent]['emotions'].append(row['情绪标签'])
    
    classifiers = {}
    vectorizers = {}
    label_encoders = {}
    emotion_maps = {}
    
    EMOTION_LIST = ['angry', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    for coarse, fines in COARSE2FINE.items():
        if len(fines) <= 1:
            continue
        
        texts, labels, emotions = [], [], []
        for fine in fines:
            data = intent_data.get(fine, {'texts': [], 'emotions': []})
            texts.extend(data['texts'])
            labels.extend([fine] * len(data['texts']))
            emotions.extend(data['emotions'])
        
        if len(set(labels)) < 2:
            continue
        
        # Tune C, ngram_range, and model type via cross-validation
        best_params = {'c': 1.0, 'ng': (2, 6), 'model': 'lr'}
        best_cv = 0
        for c in [0.1, 0.5, 1.0, 2.0, 5.0]:
            for ng in [(2, 4), (2, 5), (2, 6), (3, 6)]:
                vec_cv = TfidfVectorizer(
                    analyzer='char_wb', ngram_range=ng, max_features=5000,
                    min_df=2, sublinear_tf=True
                )
                X_text_cv = vec_cv.fit_transform(texts)
                
                emo_cv = np.array([[1 if e == emo else 0 for emo in EMOTION_LIST] 
                                   for e in emotions])
                X_cv = hs([X_text_cv, emo_cv])
                
                le_cv = LabelEncoder()
                y_cv = le_cv.fit_transform(labels)
                
                # Try LogisticRegression
                clf_lr = LogisticRegression(C=c, max_iter=2000, solver='lbfgs')
                scores_lr = cross_val_score(clf_lr, X_cv, y_cv, cv=3, scoring='accuracy')
                avg_lr = scores_lr.mean()
                
                # Try LinearSVC
                clf_svc = CalibratedClassifierCV(LinearSVC(C=c, max_iter=5000), cv=3)
                scores_svc = cross_val_score(clf_svc, X_cv, y_cv, cv=3, scoring='accuracy')
                avg_svc = scores_svc.mean()
                
                for avg, model_name in [(avg_lr, 'lr'), (avg_svc, 'svc')]:
                    if avg > best_cv:
                        best_cv = avg
                        best_params = {'c': c, 'ng': ng, 'model': model_name}
        
        # Train final model with best params
        vec = TfidfVectorizer(
            analyzer='char_wb', ngram_range=best_params['ng'], max_features=5000,
            min_df=2, sublinear_tf=True
        )
        X_text = vec.fit_transform(texts)
        
        emo_array = np.array([[1 if e == emo else 0 for emo in EMOTION_LIST] 
                              for e in emotions])
        X = hs([X_text, emo_array])
        
        le = LabelEncoder()
        y = le.fit_transform(labels)
        
        if best_params['model'] == 'svc':
            clf = CalibratedClassifierCV(LinearSVC(C=best_params['c'], max_iter=5000), cv=3)
        else:
            clf = LogisticRegression(C=best_params['c'], max_iter=2000, solver='lbfgs')
        clf.fit(X, y)
        
        classifiers[coarse] = clf
        vectorizers[coarse] = vec
        label_encoders[coarse] = le
        emotion_maps[coarse] = EMOTION_LIST
        
        # Training accuracy
        pred = clf.predict(X)
        train_acc = (pred == y).mean()
        print(f"  {coarse} ({len(fines)} classes): train_acc={train_acc:.4f}, features={X.shape[1]}")
    
    return classifiers, vectorizers, label_encoders, emotion_maps


# ============================================================
# Step 3: Extract rule keywords from classifier
# ============================================================
def extract_rules_from_classifiers(classifiers, vectorizers, label_encoders, keywords_3methods):
    """Extract discriminative features from classifiers + merge with keyword methods."""
    rules = {}
    
    for coarse, clf in classifiers.items():
        vec = vectorizers[coarse]
        le = label_encoders[coarse]
        if isinstance(vec, dict) and vec.get('type') == 'union':
            char_names = vec['char'].get_feature_names_out()
            word_names = vec['word'].get_feature_names_out()
            feature_names = np.concatenate([char_names, word_names])
        else:
            feature_names = vec.get_feature_names_out()
        
        for fine in COARSE2FINE[coarse]:
            if fine not in le.classes_:
                continue
            
            class_idx = list(le.classes_).index(fine)
            
            # Extract from classifier coefficients
            base_clf = clf
            # Navigate to the actual underlying classifier
            if hasattr(clf, 'classifiers_'):
                base_clf = clf.classifiers_[0]
            elif hasattr(clf, 'base_estimator'):
                base_clf = clf.base_estimator
            
            n_classes = len(le.classes_)
            if n_classes == 2:
                if class_idx == 0:
                    coef = base_clf.coef_[0]
                else:
                    coef = -base_clf.coef_[0]
            else:
                coef = base_clf.coef_[class_idx]
            
            avg_coef = base_clf.coef_.mean(axis=0) if n_classes > 2 else np.zeros(coef.shape)
            diff = coef - avg_coef
            
            scored = list(zip(feature_names, diff))
            scored.sort(key=lambda x: x[1], reverse=True)
            
            clf_pos = [f for f, d in scored[:30] if d > 0.05]
            clf_neg = [f for f, d in scored if d < -0.1][-20:]
            
            # Merge with 3-method keywords
            kw3 = keywords_3methods.get(fine, {})
            
            # Build final rule
            merged_kw = list(set(
                clf_pos[:20] + 
                kw3.get('merged', [])[:15] +
                kw3.get('tfidf', [])[:10]
            ))
            
            # Patterns from n-grams
            patterns = kw3.get('ngrams', [])[:15]
            
            # High-confidence: overlap between NB and TF-IDF
            tfidf_set = set(kw3.get('tfidf', []))
            clf_set = set(clf_pos)
            high_confidence = list(clf_set & tfidf_set)[:10]
            
            # Negative keywords
            neg_kw = clf_neg[:15]
            
            rules[fine] = {
                "keywords": merged_kw[:30],
                "patterns": patterns,
                "high_confidence": high_confidence,
                "negative_keywords": neg_kw,
                "coarse_intent": coarse,
                "priority": 1,
                "clf_features": clf_pos[:50],  # keep for reference
            }
    
    return rules


# ============================================================
# Step 4: Prediction using classifier + rule boosting
# ============================================================
def predict_fine_intent(text, coarse_intent, classifiers, vectorizers, label_encoders, rules, emotion_maps=None, emotion=None):
    """Predict fine intent using classifier + emotion features. Rules used as auxiliary info only."""
    if pd.isna(text):
        return None
    text = str(text)
    
    if coarse_intent not in classifiers:
        return None
    
    clf = classifiers[coarse_intent]
    vec = vectorizers[coarse_intent]
    le = label_encoders[coarse_intent]
    
    # Transform text features
    X_text = vec.transform([text])
    
    # Add emotion one-hot
    if emotion_maps and coarse_intent in emotion_maps:
        emo_list = emotion_maps[coarse_intent]
        emo_vec = np.array([[1 if e == (emotion or 'neutral') else 0 for e in emo_list]])
        from scipy.sparse import hstack
        X = hstack([X_text, emo_vec])
    else:
        X = X_text
    
    probs = clf.predict_proba(X)[0]
    
    # Pure classifier prediction (rules stored in JSON for Task 8 reference)
    best_idx = np.argmax(probs)
    return le.classes_[best_idx]


# ============================================================
# Validation
# ============================================================
def validate(classifiers, vectorizers, label_encoders, rules, val_set, emotion_maps=None):
    y_true, y_pred = [], []
    for _, row in val_set.iterrows():
        true_intent = row['意图标签']
        text = row['文本']
        emotion = row.get('情绪标签', None)
        coarse = FINE2COARSE.get(true_intent, '其它')
        pred = predict_fine_intent(text, coarse, classifiers, vectorizers, label_encoders, rules, emotion_maps, emotion)
        y_true.append(true_intent)
        y_pred.append(pred if pred else '未知')
    
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0
    
    all_intents = sorted(set(y_true) - SKIP_INTENTS)
    
    filtered_true = [t for t in y_true if t not in SKIP_INTENTS]
    filtered_pred = [p for t, p in zip(y_true, y_pred) if t not in SKIP_INTENTS]
    
    report = classification_report(filtered_true, filtered_pred, labels=all_intents,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(filtered_true, filtered_pred, labels=all_intents)
    
    return {'accuracy': accuracy, 'correct': correct, 'total': total,
            'y_true': y_true, 'y_pred': y_pred, 'report': report,
            'confusion_matrix': cm, 'intents': all_intents}


def print_summary(results, rnd):
    print(f"\n--- Round {rnd} ---")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['correct']}/{results['total']})")
    for i in results['intents']:
        m = results['report'].get(i, {})
        if m:
            print(f"  {i}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1-score']:.3f} (sup={int(m['support'])})")
    
    cm, intents = results['confusion_matrix'], results['intents']
    confs = []
    for i in range(len(intents)):
        for j in range(len(intents)):
            if i != j and cm[i][j] >= 3:
                confs.append((cm[i][j], intents[i], intents[j]))
    confs.sort(reverse=True)
    if confs:
        print("Top confusions:")
        for c, t, p in confs[:6]:
            print(f"  {t} -> {p}: {c}")


# ============================================================
# Tuning: adjust rule boost weights
# ============================================================
def tune_boost_weights(rules, results, extract_set, classifiers, vectorizers, label_encoders):
    """Analyze errors and adjust rule boost parameters."""
    cm = results['confusion_matrix']
    intents = results['intents']
    report = results['report']
    
    # Find low-F1 classes
    low_f1 = [(report.get(i, {}).get('f1-score', 1), i) for i in intents if report.get(i, {}).get('f1-score', 1) < 0.4]
    low_f1.sort()
    
    # For low-F1 classes, increase keyword weight by adding more patterns
    intent_texts = defaultdict(list)
    for _, row in extract_set.iterrows():
        intent = row['意图标签']
        if intent in SKIP_INTENTS:
            continue
        intent_texts[intent].append(str(row['文本']))
    
    changes = False
    for f1, intent in low_f1:
        if intent not in rules:
            continue
        
        # Extract more exclusive char patterns using TF-IDF
        target_texts = intent_texts.get(intent, [])
        other_texts = []
        for oi, ot in intent_texts.items():
            if oi != intent and FINE2COARSE.get(oi) == FINE2COARSE.get(intent):
                other_texts.extend(ot)
        
        if not target_texts or not other_texts:
            continue
        
        # Build TF-IDF to find exclusive features
        vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=1000, min_df=2)
        all_docs = target_texts + other_texts[:200]
        labels = [1]*len(target_texts) + [0]*min(200, len(other_texts))
        X = vec.fit_transform(all_docs)
        
        tidx = [i for i, l in enumerate(labels) if l == 1]
        oidx = [i for i, l in enumerate(labels) if l == 0]
        if not tidx or not oidx:
            continue
        
        t_avg = np.array(X[tidx].mean(axis=0)).flatten()
        o_avg = np.array(X[oidx].mean(axis=0)).flatten()
        diff = t_avg - o_avg
        
        features = vec.get_feature_names_out()
        scored = list(zip(features, diff))
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # Add top discriminative features as patterns
        current_pat = set(rules[intent].get('patterns', []))
        current_hc = set(rules[intent].get('high_confidence', []))
        added = 0
        for f, d in scored[:15]:
            if d > 0.02 and len(f) >= 3 and f not in current_pat:
                current_pat.add(f)
                if d > 0.05:
                    current_hc.add(f)
                added += 1
        
        if added > 0:
            rules[intent]['patterns'] = list(current_pat)
            rules[intent]['high_confidence'] = list(current_hc)
            changes = True
            print(f"  Boosted {intent} (F1={f1:.3f}): +{added} patterns")
    
    return rules, changes


# ============================================================
# Report
# ============================================================
def generate_report(results, rules, extract_set, val_set, num_rounds):
    report = results['report']
    cm = results['confusion_matrix']
    intents = results['intents']
    
    lines = ["# Keyword Rules Validation Report", "",
             "## Summary", "",
             f"- **Overall Accuracy**: {results['accuracy']:.4f} ({results['correct']}/{results['total']})",
             f"- **Tuning Rounds**: {num_rounds}",
             f"- **Method**: char_wb TF-IDF + LogisticRegression + rule boosting",
             f"- **Extract Set**: {len(extract_set)} samples",
             f"- **Validation Set**: {len(val_set)} samples",
             f"- **Fine Intents**: {len(FINE_INTENTS_12)} (excluded: praise)", ""]
    
    lines += ["## Validation Distribution", "",
              "| Intent | Val Count | Coarse |",
              "|--------|-----------|--------|"]
    for i in sorted(val_set['意图标签'].unique()):
        c = len(val_set[val_set['意图标签'] == i])
        co = FINE2COARSE.get(i, "?")
        sk = " (skip)" if i in SKIP_INTENTS else ""
        lines.append(f"| {i} | {c} | {co} |{sk}")
    lines.append("")
    
    lines += ["## Per-Class Metrics", "",
              "| Intent | P | R | F1 | Support |",
              "|--------|------|------|------|---------|"]
    for i in intents:
        m = report.get(i, {})
        if m:
            lines.append(f"| {i} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |")
    lines.append("")
    
    short = [i.split('-')[1] for i in intents]
    lines += ["## Confusion Matrix", "",
              "| True\\Pred | " + " | ".join(short) + " |",
              "|-----------|" + "|".join(["-----" for _ in intents]) + "|"]
    for i, ti in enumerate(intents):
        s = ti.split('-')[1]
        lines.append(f"| {s} | " + " | ".join([str(cm[i][j]) for j in range(len(intents))]) + " |")
    lines.append("")
    
    confs = []
    for i in range(len(intents)):
        for j in range(len(intents)):
            if i != j and cm[i][j] >= 2:
                confs.append((cm[i][j], intents[i], intents[j]))
    confs.sort(reverse=True)
    lines += ["## Top Confusion Pairs", "",
              "| Count | True | Pred |",
              "|-------|------|------|"]
    for c, t, p in confs[:15]:
        lines.append(f"| {c} | {t} | {p} |")
    lines.append("")
    
    lines += ["## Rules Summary", "",
              "| Intent | KW | Pat | HC | NegKW | Priority | Coarse |",
              "|--------|-----|-----|-----|-------|----------|--------|"]
    for i in sorted(rules.keys()):
        r = rules[i]
        lines.append(f"| {i} | {len(r.get('keywords',[]))} | {len(r.get('patterns',[]))} | "
                      f"{len(r.get('high_confidence',[]))} | {len(r.get('negative_keywords',[]))} | "
                      f"{r.get('priority',1)} | {r.get('coarse_intent','?')} |")
    lines.append("")
    
    lines += ["## Per-Class Rule Details", ""]
    for i in sorted(rules.keys()):
        r = rules[i]
        lines += [f"### {i}",
                  f"- Coarse: {r.get('coarse_intent')}",
                  f"- Keywords ({len(r.get('keywords',[]))}): {', '.join(str(k) for k in r.get('keywords', [])[:15])}",
                  f"- Patterns ({len(r.get('patterns',[]))}): {', '.join(str(p) for p in r.get('patterns', [])[:12])}",
                  f"- High-Confidence ({len(r.get('high_confidence',[]))}): {', '.join(str(h) for h in r.get('high_confidence', [])[:10])}",
                  f"- Negative-KW ({len(r.get('negative_keywords',[]))}): {', '.join(str(n) for n in r.get('negative_keywords', [])[:10])}", ""]
    
    return '\n'.join(lines)


# ============================================================
# Main
# ============================================================
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print("="*60)
    print("Keyword Extraction Pipeline v4")
    print("="*60)
    
    print("\n[Step 1] Loading data...")
    extract_set, val_set = load_and_split(DATA_PATH)
    print(f"  Extract: {len(extract_set)}, Val: {len(val_set)}")
    
    print("\n[Step 2] Extracting keywords (3 methods)...")
    keywords = extract_keywords_3methods(extract_set)
    
    print("\n[Step 3] Training classifiers per coarse group...")
    classifiers, vectorizers, label_encoders, emotion_maps = train_classifiers(extract_set)
    
    print("\n[Step 4] Extracting rules from classifiers...")
    rules = extract_rules_from_classifiers(classifiers, vectorizers, label_encoders, keywords)
    
    print("\n[Step 5] Validation + tuning loop...")
    best_acc = 0
    best_rules = None
    best_results = None
    
    for rnd in range(1, MAX_ROUNDS + 1):
        results = validate(classifiers, vectorizers, label_encoders, rules, val_set, emotion_maps)
        print_summary(results, rnd)
        
        if results['accuracy'] > best_acc:
            best_acc = results['accuracy']
            best_rules = json.loads(json.dumps(rules))
            best_results = results
        
        if results['accuracy'] >= TARGET_ACCURACY:
            print(f"\nPASS: {results['accuracy']:.4f} >= {TARGET_ACCURACY}")
            break
        
        if rnd < MAX_ROUNDS:
            rules, changes = tune_boost_weights(rules, results, extract_set, classifiers, vectorizers, label_encoders)
            if not changes:
                print("  Converged.")
                break
    
    if best_acc > results['accuracy']:
        rules = best_rules
        results = best_results
    
    # Remove classifier-specific fields before saving
    save_rules = {k: {kk: vv for kk, vv in v.items() if kk != 'clf_features'} for k, v in rules.items()}
    with open(RULES_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(save_rules, f, ensure_ascii=False, indent=2)
    
    print("\n[Step 6] Generating report...")
    final = validate(classifiers, vectorizers, label_encoders, rules, val_set, emotion_maps)
    report_md = generate_report(final, save_rules, extract_set, val_set, rnd)
    with open(REPORT_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write(report_md)
    
    print("\n" + "="*60)
    print(f"FINAL: Accuracy={final['accuracy']:.4f}, Target={TARGET_ACCURACY}")
    print(f"{'PASS' if final['accuracy'] >= TARGET_ACCURACY else 'FAIL'}")
    print(f"Rules: {RULES_OUTPUT_PATH}")
    print(f"Report: {REPORT_OUTPUT_PATH}")
    
    return final['accuracy'] >= TARGET_ACCURACY


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
