"""Model kurma, eşik seçme ve değerlendirme."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def build():
    # Pipeline: TF-IDF her seferinde yalnızca eğitim verisinden öğrenir
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
    )


def best_threshold(y, probs):
    """Macro-F1'i en yüksek yapan eşik."""
    return max(
        np.linspace(0.1, 0.9, 81),
        key=lambda t: f1_score(y, (probs >= t).astype(int), average="macro"),
    )


def evaluate(data):
    """Zaman sırasıyla: %60 eğitim, %20 eşik seçimi, %20 test."""
    a, b = int(len(data) * 0.6), int(len(data) * 0.8)
    train, val, test = data.iloc[:a], data.iloc[a:b], data.iloc[b:]

    model = build().fit(train["text"], train["target"])
    threshold = best_threshold(val["target"], model.predict_proba(val["text"])[:, 1])

    # Eşik seçildi; eğitim + doğrulama ile yeniden eğit, testi bir kez ölç
    model = build().fit(data.iloc[:b]["text"], data.iloc[:b]["target"])
    y = test["target"]
    preds = (model.predict_proba(test["text"])[:, 1] >= threshold).astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(build(), data["text"], data["target"], cv=cv, scoring="f1_macro")

    return {
        "threshold": float(threshold),
        "f1": f1_score(y, preds, average="macro"),
        "baseline": f1_score(y, np.ones(len(y)), average="macro"),
        "cv": cv_f1.mean(),
        "cv_std": cv_f1.std(),
        "matrix": confusion_matrix(y, preds),
        "report": classification_report(
            y, preds, target_names=["doğru", "yanlış"], zero_division=0
        ),
    }