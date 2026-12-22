"""Gender classification on the users table.

The recorded ``gender`` label has three values: ``female`` (448), ``male`` (452)
and ``none`` (440, i.e. undisclosed / not stated). Company and age are almost
independent of the label, so the only usable signal is the first name. The model
is a character n-gram TF-IDF + logistic regression pipeline.

This is a technical exercise on recorded labels, **not** a claim about a person's
gender identity. Name-based gender inference is a proxy that can be wrong and is
legally/ethically unsuitable for consequential decisions; the API therefore
returns probabilities, a confidence flag and a caveat, and treats
``none`` as "undisclosed".
"""
from __future__ import annotations

import re
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .data import add_user_features

GENDER_LABELS = ["female", "male", "none"]
GENDER_MODELS: dict[str, dict] = {
    "majority": {"label": "Baseline: majority class", "kind": "dummy"},
    "demographics": {"label": "Baseline: age + company", "kind": "demographics"},
    "name_only": {"label": "First name only (char TF-IDF + LR)", "kind": "name_only"},
    "full": {"label": "First name + company + age (selected)", "kind": "full"},
}
SELECTED_GENDER_MODEL = "full"
CAVEAT = (
    "Name-based gender inference is a statistical proxy for the recorded label, "
    "not a statement about gender identity. 'none' means undisclosed/not stated. "
    "Do not use this output for consequential decisions about people."
)


class GenderInputError(ValueError):
    """Raised when a gender-prediction request is invalid."""

    def __init__(self, message: str, code: str = "invalid_input"):
        super().__init__(message)
        self.message = message
        self.code = code


# ---------------------------------------------------------------------------
# Feature helpers / pipelines
# ---------------------------------------------------------------------------
def clean_first_name(name: str) -> str:
    """Lower-case the first token and keep letters only."""
    token = str(name).strip().split()[0] if str(name).strip() else ""
    return re.sub(r"[^a-z]", "", token.lower())


def _name_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)


def make_gender_estimator(model_key: str = SELECTED_GENDER_MODEL) -> Pipeline:
    """Build an unfitted classifier for a registry key."""
    kind = GENDER_MODELS[model_key]["kind"]
    clf = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced", random_state=config.RANDOM_STATE)
    if kind == "dummy":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent", random_state=config.RANDOM_STATE))])
    if kind == "demographics":
        pre = ColumnTransformer(
            [
                ("company", OneHotEncoder(handle_unknown="ignore"), ["company"]),
                ("age", StandardScaler(), ["age"]),
            ]
        )
        return Pipeline([("pre", pre), ("clf", clf)])
    if kind == "name_only":
        pre = ColumnTransformer([("first_name", _name_vectorizer(), "first_name")])
        return Pipeline([("pre", pre), ("clf", clf)])
    if kind == "full":
        pre = ColumnTransformer(
            [
                ("first_name", _name_vectorizer(), "first_name"),
                ("company", OneHotEncoder(handle_unknown="ignore"), ["company"]),
                ("age", StandardScaler(), ["age"]),
            ]
        )
        return Pipeline([("pre", pre), ("clf", clf)])
    raise KeyError(f"Unknown gender model kind: {kind}")


def _metrics(y_true, y_pred, y_proba=None, labels=GENDER_LABELS) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
    }
    if y_proba is not None:
        try:
            out["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_gender(users: pd.DataFrame, test_size: float = 0.2, seed: int = config.RANDOM_STATE) -> dict:
    """Holdout comparison of four classifiers, 5-fold CV and a binary sensitivity check."""
    data = add_user_features(users)
    X = data[["first_name", "company", "age"]]
    y = data["gender"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

    rows, holdout_preds, holdout_probas = [], [], {}
    for key, spec in GENDER_MODELS.items():
        est = make_gender_estimator(key)
        est.fit(X_tr, y_tr)
        pred = est.predict(X_te)
        proba = est.predict_proba(X_te) if hasattr(est, "predict_proba") else None
        m = _metrics(y_te, pred, proba)
        rows.append({"model": key, "label": spec["label"], **m})
        if key == SELECTED_GENDER_MODEL:
            holdout_preds = pd.DataFrame(
                {
                    "index": X_te.index.to_numpy(),
                    "name": data.loc[X_te.index, "name"].to_numpy(),
                    "first_name": X_te["first_name"].to_numpy(),
                    "company": X_te["company"].to_numpy(),
                    "age": X_te["age"].to_numpy(),
                    "actual": y_te.to_numpy(),
                    "predicted": pred,
                }
            )
            classes = list(est.classes_)
            for i, cls in enumerate(classes):
                holdout_preds[f"p_{cls}"] = proba[:, i]
            holdout_preds["confidence"] = proba.max(axis=1)
            holdout_probas = {"classes": classes}

    comparison = pd.DataFrame(rows)
    comparison["accuracy"] = comparison["accuracy"].round(4)
    comparison["macro_f1"] = comparison["macro_f1"].round(4)
    comparison["weighted_f1"] = comparison["weighted_f1"].round(4)
    if "log_loss" in comparison.columns:
        comparison["log_loss"] = comparison["log_loss"].round(4)

    # ---- 5-fold stratified CV for the selected model ----------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_rows = []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        est = make_gender_estimator(SELECTED_GENDER_MODEL)
        est.fit(X.iloc[tr], y.iloc[tr])
        pred = est.predict(X.iloc[te])
        m = _metrics(y.iloc[te], pred, None)
        cv_rows.append({"fold": fold, **m})
    cv = pd.DataFrame(cv_rows)

    # ---- confusion matrix and per-class report on the holdout -------------
    cm = confusion_matrix(y_te, holdout_preds["predicted"], labels=GENDER_LABELS)
    cm_df = pd.DataFrame(cm, index=[f"actual_{c}" for c in GENDER_LABELS], columns=[f"pred_{c}" for c in GENDER_LABELS])
    report = classification_report(y_te, holdout_preds["predicted"], labels=GENDER_LABELS, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        {
            "class": GENDER_LABELS,
            "precision": [report[c]["precision"] for c in GENDER_LABELS],
            "recall": [report[c]["recall"] for c in GENDER_LABELS],
            "f1": [report[c]["f1-score"] for c in GENDER_LABELS],
            "support": [int(report[c]["support"]) for c in GENDER_LABELS],
        }
    ).round(4)

    # ---- binary sensitivity: male vs female (drop 'none') -----------------
    binary_data = data[data["gender"] != "none"]
    Xb, yb = binary_data[["first_name", "company", "age"]], binary_data["gender"]
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=test_size, random_state=seed, stratify=yb)
    est_b = make_gender_estimator(SELECTED_GENDER_MODEL)
    est_b.fit(Xb_tr, yb_tr)
    pb = est_b.predict(Xb_te)
    mb = _metrics(yb_te, pb, None, labels=["female", "male"])
    cvb = []
    for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xb, yb):
        e = make_gender_estimator(SELECTED_GENDER_MODEL)
        e.fit(Xb.iloc[tr], yb.iloc[tr])
        cvb.append(accuracy_score(yb.iloc[te], e.predict(Xb.iloc[te])))
    binary = {
        "n_users": int(len(binary_data)),
        "n_test": int(len(yb_te)),
        "accuracy": round(mb["accuracy"], 4),
        "macro_f1": round(mb["macro_f1"], 4),
        "cv_accuracy_mean": round(float(np.mean(cvb)), 4),
        "cv_accuracy_sd": round(float(np.std(cvb, ddof=1)), 4),
        "majority_baseline": round(float(yb_te.value_counts(normalize=True).max()), 4),
    }

    return {
        "comparison": comparison,
        "cv": cv,
        "cv_summary": {
            "accuracy_mean": round(float(cv["accuracy"].mean()), 4),
            "accuracy_sd": round(float(cv["accuracy"].std(ddof=1)), 4),
            "macro_f1_mean": round(float(cv["macro_f1"].mean()), 4),
            "macro_f1_sd": round(float(cv["macro_f1"].std(ddof=1)), 4),
        },
        "confusion": cm_df,
        "per_class": per_class,
        "holdout": holdout_preds,
        "holdout_proba_classes": holdout_probas.get("classes", []),
        "binary": binary,
        "majority_baseline": round(float(y_te.value_counts(normalize=True).max()), 4),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


# ---------------------------------------------------------------------------
# Deployed classifier
# ---------------------------------------------------------------------------
class GenderClassifier:
    """Three-class gender classifier with probabilities and a caveat."""

    def __init__(
        self,
        pipeline: Pipeline,
        model_key: str = SELECTED_GENDER_MODEL,
        model_version: str = config.MODEL_VERSION,
        trained_at: str | None = None,
        metrics: dict | None = None,
    ):
        self.pipeline = pipeline
        self.model_key = model_key
        self.model_version = model_version
        self.trained_at = trained_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.metrics = metrics or {}
        self.classes = list(pipeline.classes_)
        self.known_companies = sorted(
            pipeline.named_steps["pre"].named_transformers_["company"].categories_[0].tolist()
        )
        self._company_lookup = {c.lower(): c for c in self.known_companies}

    def _resolve(self, name: str, company: str, age) -> tuple[str, str, float]:
        if name is None or str(name).strip() == "":
            raise GenderInputError("'name' is required.", code="missing_field")
        if len(str(name).strip()) > 120:
            raise GenderInputError("'name' must be at most 120 characters.", code="invalid_value")
        if company is None or str(company).strip() == "":
            raise GenderInputError("'company' is required.", code="missing_field")
        comp = self._company_lookup.get(str(company).strip().lower())
        if comp is None:
            raise GenderInputError(
                f"Unsupported company '{company}'. Supported values: {', '.join(self.known_companies)}.",
                code="unsupported_value",
            )
        try:
            age_val = float(age)
        except (TypeError, ValueError) as exc:
            raise GenderInputError("'age' must be a number between 18 and 100.", code="invalid_number") from exc
        if not np.isfinite(age_val) or age_val < 18 or age_val > 100:
            raise GenderInputError("'age' must be between 18 and 100.", code="invalid_number")
        return str(name).strip(), comp, age_val

    def predict(self, name: str, company: str, age) -> dict:
        """Predict the recorded gender label for one user."""
        name, comp, age_val = self._resolve(name, company, age)
        first = clean_first_name(name)
        frame = pd.DataFrame([{"first_name": first, "company": comp, "age": age_val}])
        proba = self.pipeline.predict_proba(frame)[0]
        probs = {cls: round(float(p), 4) for cls, p in zip(self.classes, proba)}
        order = np.argsort(proba)[::-1]
        label = self.classes[int(order[0])]
        confidence = float(proba[int(order[0])])
        if confidence >= 0.70:
            confidence_band = "high"
        elif confidence >= 0.50:
            confidence_band = "medium"
        else:
            confidence_band = "low"
        interpretation = "undisclosed / not stated" if label == "none" else label
        return {
            "label": label,
            "interpretation": interpretation,
            "confidence": round(confidence, 4),
            "confidence_band": confidence_band,
            "probabilities": probs,
            "runner_up": self.classes[int(order[1])],
            "first_name_used": first,
            "model_version": self.model_version,
            "caveat": CAVEAT,
        }

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = [
            self.predict(name=r["name"], company=r["company"], age=r["age"])
            for r in frame.to_dict(orient="records")
        ]
        return pd.DataFrame(rows)


def fit_final_gender_model(users: pd.DataFrame, metrics: dict | None = None) -> GenderClassifier:
    """Fit the selected classifier on all 1,340 users."""
    data = add_user_features(users)
    pipeline = make_gender_estimator(SELECTED_GENDER_MODEL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(data[["first_name", "company", "age"]], data["gender"])
    return GenderClassifier(pipeline=pipeline, metrics=metrics or {})
