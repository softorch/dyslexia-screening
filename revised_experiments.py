"""
revised_experiments.py
======================
Leakage-safe experiments for:
  "Ensemble Machine Learning Model for the Early Detection of Dyslexia" (Nwogu, PhD, ACETEL-NOUN)

Implements the revised methodology of Chapter Three:
  * all preprocessing and RF-RFE feature selection fitted INSIDE each training fold (sklearn Pipeline)
  * out-of-fold (OOF) stacking: the meta-learner is trained only on predictions that each base
    learner made for records it did not see (StackingClassifier, cv=5, predict_proba)
  * calibrated logistic-regression meta-learner, compared with an RF meta-learner and soft voting
  * nested cross-validation (outer: 5x5 repeated stratified folds; inner: 3-fold randomised search)
  * threshold chosen on TRAINING out-of-fold scores for sensitivity >= 0.85 (never on test data)
  * localisation-ready loading: ADAPTERS map any source (Dytective desktop/tablet now, a Nigerian
    dataset later) to one schema, so the rest of the pipeline is unchanged (Section 3.3)
  * external validation on a second dataset + bootstrap confidence intervals, and local adaptation
    with learning curves (Experiments 3 and 4)
  * optional modern learners: LightGBM, CatBoost, TabPFN,
    and an LLM-embedding classifier (serialised rows -> open-weight LM embeddings -> logistic head)

Optional packages are detected automatically; models whose package is missing are skipped and
reported, so the script always runs.  Install everything with:
  pip install scikit-learn xgboost lightgbm catboost tabpfn shap transformers torch

Usage
-----
  python revised_experiments.py --dytective Dyt-desktop.csv --out results/
  python revised_experiments.py --dytective Dyt-desktop.csv --external Dyt-tablet.csv --adapt --out results/
  # later, with Nigerian data (after editing ADAPTERS["nigeria_template"]):
  python revised_experiments.py --dytective Dyt-desktop.csv --external nigeria.csv --adapter nigeria_template --adapt
  python revised_experiments.py --synthetic --fast --out results_demo/      # smoke test, no data needed
"""
from __future__ import annotations

# --- macOS OpenMP fix -------------------------------------------------------------------------
# XGBoost/LightGBM and PyTorch each ship their own OpenMP runtime. On Apple Silicon, loading
# PyTorch FIRST and then training XGBoost/LightGBM crashes with "segmentation fault". So the tree
# libraries are imported here, before anything can import torch, and torch is only imported later
# (lazily) by the LLM / TabPFN learners. torch_is_safe() below double-checks this in a subprocess.
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
try:
    import xgboost as _xgb  # noqa: F401
except ImportError:
    pass
try:
    import lightgbm as _lgb  # noqa: F401
except ImportError:
    pass
# ---------------------------------------------------------------------------------------------

import argparse
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
TARGET_SENSITIVITY = 0.85
MIN_POSITIVES_TARGET_ONLY = 15   # below this, a target-only stack cannot be trained/thresholded reliably
NO_TABPFN = False  # set by --no-tabpfn
FAST = False  # set by --fast (smaller RFE forest, bigger elimination steps)


# ----------------------------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------------------------
# Localisation-ready loading (Section 3.3).  Every source is mapped by an ADAPTER to one common
# schema, so everything downstream is identical for Dytective desktop, Dytective tablet and a
# future Nigerian dataset.  To add Nigerian data: copy the "nigeria_template" entry, fill in the
# column names of your CSV, and run with --external / --adapt.
ADAPTERS = {
    "dytective": {                       # Dyt-desktop.csv and Dyt-tablet.csv (Rello et al., 2020)
        "label": "Dyslexia", "positive": ["yes"],
        "rename": {},                    # columns already follow Gender, Nativelang, ..., Clicks1..Missrate32
        "binary": {"Gender": {"male": 1, "female": 0},
                   "Nativelang": {"yes": 1, "no": 0}, "Otherlang": {"yes": 1, "no": 0}},
    },
    "nigeria_template": {                # EXAMPLE ONLY - edit to match the Nigerian CSV (Appendix C)
        "label": "label", "positive": ["1", "yes", "at risk"],
        "rename": {"sex": "Gender", "age": "Age", "first_language_test": "Nativelang",
                   "other_language": "Otherlang",
                   # task -> Dytective level mapping, e.g. Yoruba letter-sound task to level 1:
                   "yor_lettersound_clicks": "Clicks1", "yor_lettersound_hits": "Hits1",
                   "yor_lettersound_misses": "Misses1", "yor_lettersound_score": "Score1",
                   "yor_lettersound_accuracy": "Accuracy1", "yor_lettersound_missrate": "Missrate1"},
        "binary": {"Gender": {"male": 1, "female": 0, "1": 1, "0": 0}},
        "context": ["language", "school_type", "location", "device"],   # kept for subgroup analysis
    },
}


def load_dataset(path: str, adapter: str = "dytective", schema_columns=None):
    """Read any screening CSV, map it to the common schema with the named adapter, and return
    (X, y, context).  If schema_columns is given (the development columns), X is re-indexed to
    them: levels the source does not have become NaN and are imputed inside the pipeline (with a
    missing-value indicator), so the trained model always receives a complete input vector."""
    cfg = ADAPTERS[adapter]
    df = pd.read_csv(path, sep=None, engine="python", decimal=",")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=cfg.get("rename", {}))
    y = df[cfg["label"]].astype(str).str.strip().str.lower().isin(cfg["positive"]).astype(int)
    context = df[[c for c in cfg.get("context", []) if c in df.columns]].copy()
    X = df.drop(columns=[cfg["label"]] + list(context.columns))
    for col, m in cfg.get("binary", {}).items():
        if col in X.columns:
            X[col] = X[col].astype(str).str.strip().str.lower().map(m)
    X = X.apply(pd.to_numeric, errors="coerce")          # 'object' columns -> numbers (Fig. 4.11)
    if schema_columns is not None:
        missing = [c for c in schema_columns if c not in X.columns]
        if missing:
            print(f"  adapter '{adapter}': {len(missing)} schema columns absent in {os.path.basename(path)}"
                  " -> imputed inside the pipeline")
        X = X.reindex(columns=schema_columns)
    return X, y, context


def load_dytective(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Backward-compatible wrapper for Dyt-desktop.csv / Dyt-tablet.csv."""
    X, y, _ = load_dataset(path, "dytective")
    return X, y


def make_synthetic(n: int = 1200, p: int = 196, prevalence: float = 0.108, seed: int = SEED):
    """Synthetic data with the Dytective shape, ONLY for smoke-testing the pipeline."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    X = rng.normal(size=(n, p))
    X[:, :12] += y[:, None] * rng.uniform(0.3, 0.9, 12)  # 12 weakly informative features
    cols = ["Gender", "Nativelang", "Otherlang", "Age"] + [f"f{i}" for i in range(5, p + 1)]
    X = pd.DataFrame(X, columns=cols)
    X["Gender"] = (X["Gender"] > 0).astype(int)
    X["Nativelang"] = (X["Nativelang"] > -1).astype(int)
    X["Otherlang"] = (X["Otherlang"] > 0).astype(int)
    X["Age"] = rng.integers(7, 18, n)
    return X, pd.Series(y, name="Dyslexia")


# ----------------------------------------------------------------------------------------------
# 2. Leakage-safe preprocessing (fitted inside each fold because it lives in the Pipeline)
# ----------------------------------------------------------------------------------------------
def preprocess(k_features: int | None = 30) -> list:
    steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
             ("scale", StandardScaler())]
    if k_features:
        steps.append(("rfe", RFE(RandomForestClassifier(n_estimators=50 if FAST else 200,
                                                        class_weight="balanced", n_jobs=-1, random_state=SEED),
                                 n_features_to_select=k_features, step=0.3 if FAST else 0.1)))
    return steps


# ----------------------------------------------------------------------------------------------
# 3. Base learners (optional ones are added only if their package is installed)
# ----------------------------------------------------------------------------------------------
class LLMEmbeddingClassifier(ClassifierMixin, BaseEstimator):
    """LLM-embedding classifier of Section 3.5.3: serialise each (selected-feature) row to text, embed it with a
    locally run open-weight language model, and fit a logistic-regression head.
    Runs locally, so no pupil data leaves the machine (NDPA 2023)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", C: float = 1.0,
                 feature_names=None, batch_size: int = 32):
        self.model_name, self.C, self.feature_names, self.batch_size = model_name, C, feature_names, batch_size

    def _serialise(self, X):
        names = self.feature_names or [f"feature {i}" for i in range(X.shape[1])]
        return ["; ".join(f"{n} is {v:.2f}" for n, v in zip(names, row)) for row in np.asarray(X)]

    _cache: dict = {}   # text -> embedding, shared across folds (identical rows are embedded once)
    _models: dict = {}  # (model name, device) -> (tokenizer, model): loaded once per run, not per fold

    @staticmethod
    def _load(name, dev):
        """Load the language model once. The copy already on this computer is used first, so no
        internet connection is needed after the first download (and no time is lost retrying the
        Hugging Face Hub when offline); it is downloaded only if it is not yet on the computer."""
        key = (name, dev)
        if key not in LLMEmbeddingClassifier._models:
            from transformers import AutoModel, AutoTokenizer
            try:
                tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
                lm = AutoModel.from_pretrained(name, local_files_only=True)
            except OSError:                          # not downloaded yet: needs internet once
                print(f"  downloading {name} (needed once)...")
                tok = AutoTokenizer.from_pretrained(name)
                lm = AutoModel.from_pretrained(name)
            LLMEmbeddingClassifier._models[key] = (tok, lm.to(dev).eval())
        return LLMEmbeddingClassifier._models[key]

    def _embed(self, texts):
        import torch
        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = "mps"                       # Apple Silicon (M1-M5) graphics processor
        else:
            dev = "cpu"
        if not hasattr(self, "_tok"):
            self._tok, self._lm = LLMEmbeddingClassifier._load(self.model_name, dev)
        todo = [t for t in dict.fromkeys(texts) if t not in LLMEmbeddingClassifier._cache]
        with torch.no_grad():
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                enc = self._tok(chunk, padding=True, truncation=True, max_length=512,
                                return_tensors="pt").to(dev)
                h = self._lm(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1)
                emb = ((h * m).sum(1) / m.sum(1)).cpu().numpy()        # mean pooling
                LLMEmbeddingClassifier._cache.update(zip(chunk, emb))
        return np.vstack([LLMEmbeddingClassifier._cache[t] for t in texts])

    def __getstate__(self):   # do not pickle the language model with the saved ensemble
        return {k: v for k, v in self.__dict__.items() if k not in ("_tok", "_lm")}

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.head_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        self.head_.fit(self._embed(self._serialise(X)), y)
        return self

    def predict_proba(self, X):
        return self.head_.predict_proba(self._embed(self._serialise(X)))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


TORCH_STATUS = {"safe": None, "cuda": False, "mps": False, "detail": ""}

_TORCH_SELF_TEST = r"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
X = np.random.rand(300, 10); y = np.random.randint(0, 2, 300)
try:
    import xgboost; xgboost.XGBClassifier(n_estimators=20).fit(X, y)
except ImportError:
    pass
try:
    import lightgbm; lightgbm.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, y)
except ImportError:
    pass
import torch
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
(torch.ones(64, 64, device=dev) @ torch.ones(64, 64, device=dev)).sum().item()
try:
    xgboost.XGBClassifier(n_estimators=20).fit(X, y)
    lightgbm.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, y)
except NameError:
    pass
print("TORCH_OK", torch.cuda.is_available(), torch.backends.mps.is_available())
"""


def torch_is_safe() -> bool:
    """Runs the tree-libraries + PyTorch combination in a separate process (in the same import order
    as this script). If that process crashes, PyTorch-based learners are switched off so the main
    run cannot crash."""
    if TORCH_STATUS["safe"] is not None:
        return TORCH_STATUS["safe"]
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        TORCH_STATUS.update(safe=False, detail="PyTorch not installed")
        return False
    try:
        r = subprocess.run([sys.executable, "-c", _TORCH_SELF_TEST], capture_output=True, text=True, timeout=600)
        ok = r.returncode == 0 and "TORCH_OK" in r.stdout
        if ok:
            parts = r.stdout.strip().split()
            TORCH_STATUS.update(safe=True, cuda=parts[-2] == "True", mps=parts[-1] == "True")
        else:
            TORCH_STATUS.update(safe=False, detail=f"self-test crashed (exit code {r.returncode})")
    except Exception as e:  # noqa: BLE001
        TORCH_STATUS.update(safe=False, detail=f"self-test failed: {e}")
    return TORCH_STATUS["safe"]


def gpu_available() -> bool:
    """True only for an NVIDIA (CUDA) GPU, which XGBoost can use."""
    torch_is_safe()
    return TORCH_STATUS["cuda"]


def apple_gpu_available() -> bool:
    torch_is_safe()
    return TORCH_STATUS["mps"]


def base_learners(fast: bool = False, use_llm: bool = False) -> tuple[dict, list]:
    n = 100 if fast else 400
    learners = {
        "RF": RandomForestClassifier(n_estimators=n, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "ET": ExtraTreesClassifier(n_estimators=n, class_weight="balanced", n_jobs=-1, random_state=SEED),
    }
    skipped = []
    try:
        from xgboost import XGBClassifier
        learners["XGBoost"] = XGBClassifier(n_estimators=n, learning_rate=0.05, max_depth=5, subsample=0.8,
                                            colsample_bytree=0.7, scale_pos_weight=8.3, eval_metric="logloss",
                                            tree_method="hist", device="cuda" if gpu_available() else "cpu",
                                            n_jobs=-1, random_state=SEED)
    except ImportError:
        learners["HistGB"] = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
        skipped.append("XGBoost (using sklearn HistGradientBoosting as stand-in)")
    try:
        from lightgbm import LGBMClassifier
        learners["LightGBM"] = LGBMClassifier(n_estimators=n, learning_rate=0.05, num_leaves=31,
                                              is_unbalance=True, verbose=-1, random_state=SEED)
    except ImportError:
        skipped.append("LightGBM")
    try:
        from catboost import CatBoostClassifier
        learners["CatBoost"] = CatBoostClassifier(iterations=n, depth=6, auto_class_weights="Balanced",
                                                  verbose=0, random_seed=SEED)
    except ImportError:
        skipped.append("CatBoost")
    if NO_TABPFN:
        skipped.append("TabPFN (disabled with --no-tabpfn)")
    elif not torch_is_safe():
        skipped.append(f"TabPFN (PyTorch cannot run safely here: {TORCH_STATUS['detail']})")
    elif not os.environ.get("TABPFN_TOKEN"):
        skipped.append("TabPFN (no TABPFN_TOKEN set: accept the licence at ux.priorlabs.ai and add the key)")
    else:
        try:
            from tabpfn import TabPFNClassifier
            learners["TabPFN"] = TabPFNClassifier(random_state=SEED)
        except ImportError:
            skipped.append("TabPFN (package not installed)")
    if use_llm:
        import importlib.util
        if importlib.util.find_spec("transformers") is None:
            skipped.append("LLM-embedding classifier (transformers not installed)")
        elif not torch_is_safe():
            skipped.append(f"LLM-embedding classifier (PyTorch cannot run safely here: {TORCH_STATUS['detail']})")
        else:
            learners["LLM-embed"] = LLMEmbeddingClassifier()
    return learners, skipped


def with_prep(est, k):
    return Pipeline(preprocess(k) + [("model", est)])


# ----------------------------------------------------------------------------------------------
# 4. Out-of-fold stacked ensemble (Section 3.6, Algorithm 3.1)
# ----------------------------------------------------------------------------------------------
def to_logit(P):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return np.log(P / (1 - P))


def build_stack(learners: dict, k: int, meta: str = "lr", passthrough: bool = False):
    """Pipeline = [preprocessing + RF-RFE] -> calibrated StackingClassifier.
    Because the whole object is a Pipeline, preprocessing and RF-RFE are refitted on the training
    part of every outer fold (no leakage), but only once per fold rather than once per base learner.
    StackingClassifier(cv=5) builds the out-of-fold meta-feature matrix Z (n x M) from
    predict_proba, trains the meta-learner on Z, then refits the base learners on all training data."""
    estimators = [(name, clone(est)) for name, est in learners.items()]
    if meta == "lr":
        final = Pipeline([("logit", FunctionTransformer(to_logit)),
                          ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))])
    else:  # Random Forest meta-learner (Phase I design, now trained out-of-fold)
        final = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)
    stack = StackingClassifier(estimators=estimators, final_estimator=final,
                               cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                               stack_method="predict_proba", passthrough=passthrough, n_jobs=1)
    # isotonic calibration of the stack, fitted by internal CV on training data only
    calibrated = CalibratedClassifierCV(stack, method="isotonic", cv=3)
    return Pipeline(preprocess(k) + [("model", calibrated)])


def build_voting(learners: dict, k: int):
    return Pipeline(preprocess(k) + [("model", VotingClassifier([(n, clone(e)) for n, e in learners.items()],
                                                                 voting="soft"))])


# ----------------------------------------------------------------------------------------------
# 5. Thresholds and metrics
# ----------------------------------------------------------------------------------------------
def choose_threshold(y, scores, target=TARGET_SENSITIVITY):
    """Highest threshold whose sensitivity >= target. Uses TRAINING out-of-fold scores only."""
    for t in np.sort(np.unique(scores))[::-1]:
        if ((scores >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) >= target:
            return float(t)
    return 0.5


def metrics(y, p, t):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "Sensitivity": tp / max(tp + fn, 1), "Specificity": tn / max(tn + fp, 1),
            "Precision_PPV": tp / max(tp + fp, 1), "NPV": tn / max(tn + fn, 1),
            "F1": f1_score(y, yhat, zero_division=0), "Balanced_Acc": balanced_accuracy_score(y, yhat),
            "Accuracy": (tp + tn) / len(y), "Brier": brier_score_loss(y, p), "Threshold": t}


def bootstrap_ci(y, p, t, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = []
    for _ in range(n_boot):  # stratified bootstrap
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        stats.append(metrics(y[idx], p[idx], t))
    df = pd.DataFrame(stats)
    return df.quantile(0.025).to_dict(), df.quantile(0.975).to_dict()


# ----------------------------------------------------------------------------------------------
# 6. Nested cross-validation (Section 3.7.1)
# ----------------------------------------------------------------------------------------------
LAST_YOUDEN = {"t": None}


def youden_threshold(y, scores):
    """Threshold maximising sensitivity + specificity - 1 (reported alongside the main rule)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, scores)
    k = int(np.argmax(tpr - fpr))
    return float(min(thr[k], 1.0))


def fit_with_threshold(model, X, y, inner_seed):
    """Fit on the outer-training data; derive the threshold from OOF scores on that data only."""
    oof = cross_val_predict(clone(model), X, y, method="predict_proba",
                            cv=StratifiedKFold(3, shuffle=True, random_state=inner_seed))[:, 1]
    t = choose_threshold(np.asarray(y), oof)
    LAST_YOUDEN["t"] = youden_threshold(np.asarray(y), oof)
    fitted = clone(model).fit(X, y)
    return fitted, t


def nested_cv(models: dict, X, y, repeats=5, folds=5, out_dir="results"):
    """Saves after every (model, outer fold) and RESUMES from nested_cv_folds.csv if it exists, so a
    disconnected Colab session can simply be re-run with the same --out folder."""
    path = os.path.join(out_dir, "nested_cv_folds.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    finished = set(zip(done["model"], done["outer_fold"])) if len(done) else set()
    if finished:
        print(f"Resuming: {len(finished)} (model, fold) results already saved in {path}")
    rows = done.to_dict("records")
    outer = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    for i, (tr, te) in enumerate(outer.split(X, y)):
        for name, model in models.items():
            if (name, i) in finished:
                continue
            t0 = time.time()
            fitted, t = fit_with_threshold(model, X.iloc[tr], y.iloc[tr], inner_seed=SEED + i)
            p = fitted.predict_proba(X.iloc[te])[:, 1]
            r = metrics(y.iloc[te].values, p, t)
            r.update(model=name, outer_fold=i, seconds=round(time.time() - t0, 1))
            rows.append(r)
            pred_path = os.path.join(out_dir, "nested_cv_predictions.csv")
            pd.DataFrame({"model": name, "outer_fold": i, "row": te, "y": y.iloc[te].values, "p": p,
                          "threshold": t}).to_csv(pred_path, mode="a", index=False,
                                                  header=not os.path.exists(pred_path))
            pd.DataFrame(rows).to_csv(path, index=False)           # checkpoint
            print(f"[fold {i+1:02d}/{folds*repeats}] {name:34s} PR-AUC={r['PR_AUC']:.3f} ROC-AUC={r['ROC_AUC']:.3f} "
                  f"Sens={r['Sensitivity']:.3f} Spec={r['Specificity']:.3f}  ({r['seconds']:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res = res[res["model"].isin(models.keys())]
    cols = ["PR_AUC", "ROC_AUC", "Sensitivity", "Specificity", "Precision_PPV", "F1", "Balanced_Acc", "Brier"]
    summ = res.groupby("model")[cols].agg(["mean", lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s))])
    summ.columns = [f"{a}_{'mean' if b == 'mean' else 'ci95'}" for a, b in summ.columns]
    summ.sort_values("PR_AUC_mean", ascending=False).to_csv(os.path.join(out_dir, "nested_cv_summary.csv"))
    return res, summ


def delong_test(y, p1, p2):
    """DeLong et al. (1988) test for two correlated ROC AUCs (fast implementation)."""
    from scipy import stats
    y = np.asarray(y); p1 = np.asarray(p1); p2 = np.asarray(p2)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def components(p):
        xp, xn = p[pos], p[neg]
        v10 = np.array([((xp_i > xn).sum() + 0.5 * (xp_i == xn).sum()) / n for xp_i in xp])
        v01 = np.array([((xp > xn_j).sum() + 0.5 * (xp == xn_j).sum()) / m for xn_j in xn])
        return v10.mean(), v10, v01

    a1, v10_1, v01_1 = components(p1)
    a2, v10_2, v01_2 = components(p2)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return float(a1), float(a2), float(z), float(2 * stats.norm.sf(abs(z)))


def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio corrected resampled t-test for two models' fold scores."""
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var) if var > 0 else 0.0
    return t, 2 * stats.t.sf(abs(t), k - 1)


# ----------------------------------------------------------------------------------------------
# 7. Meta-learner weights and SHAP (Sections 4.8 and 4.10)
# ----------------------------------------------------------------------------------------------
def meta_coefficients(calibrated_stack):
    coefs = []
    if isinstance(calibrated_stack, Pipeline):
        calibrated_stack = calibrated_stack.named_steps["model"]
    for cc in calibrated_stack.calibrated_classifiers_:
        st = cc.estimator
        lr = st.final_estimator_.named_steps["lr"]
        coefs.append(pd.Series(lr.coef_[0], index=[n for n, _ in st.estimators]))
    return pd.concat(coefs, axis=1).agg(["mean", "std"], axis=1)


SKILL_LEVELS = {range(1, 5): "Phonological/alphabetic awareness", range(5, 10): "Auditory discrimination",
                range(10, 14): "Lexical awareness / auditory WM", range(14, 18): "Executive / visual discrimination",
                range(18, 22): "Pseudoword spelling / sequential WM", range(22, 24): "Missing letters (orthographic)",
                range(24, 26): "Morphological / syntactic awareness", range(26, 30): "Error detection / syllables",
                range(30, 31): "Word segmentation", range(31, 33): "Sequential visual WM"}


def skill_group_of(col):
    if col in ("Gender", "Nativelang", "Otherlang", "Age"):
        return "Demographics"
    digits = "".join(ch for ch in col if ch.isdigit())
    if digits:
        for rg, g in SKILL_LEVELS.items():
            if int(digits) in rg:
                return g
    return "Other"


def skill_group_map(columns):
    groups = {}
    for c in columns:
        groups.setdefault(skill_group_of(c), []).append(c)
    return groups


def shap_summary(model, X_background, X_explain, out_dir):
    try:
        import shap
    except ImportError:
        print("shap not installed: skipping SHAP analysis")
        return
    f = lambda A: model.predict_proba(pd.DataFrame(A, columns=X_explain.columns))[:, 1]
    explainer = shap.Explainer(f, shap.sample(X_background, 100, random_state=SEED))
    sv = explainer(X_explain.iloc[:300])
    imp = pd.Series(np.abs(sv.values).mean(0), index=X_explain.columns).sort_values(ascending=False)
    imp.to_csv(os.path.join(out_dir, "shap_global_importance.csv"))
    # aggregate Dytective features by game level -> skill group (Section 3.2)
    def level(col):
        digits = "".join(ch for ch in col if ch.isdigit())
        return int(digits) if digits else None
    groups = {range(1, 5): "Phonological/alphabetic awareness", range(5, 10): "Auditory discrimination",
              range(10, 14): "Lexical awareness / auditory WM", range(14, 18): "Executive / visual discrimination",
              range(18, 22): "Pseudoword spelling / sequential WM", range(22, 24): "Missing letters (orthographic)",
              range(24, 26): "Morphological / syntactic awareness", range(26, 30): "Error detection / syllables",
              range(30, 31): "Word segmentation", range(31, 33): "Sequential visual WM"}
    def group(col):
        if col in ("Gender", "Nativelang", "Otherlang", "Age"):
            return "Demographics"
        lv = level(col)
        for rg, g in groups.items():
            if lv in rg:
                return g
        return "Other"
    imp.groupby(imp.index.map(group)).sum().sort_values(ascending=False).to_csv(
        os.path.join(out_dir, "shap_by_skill_group.csv"))


# ----------------------------------------------------------------------------------------------
# 8. Fairness (Section 3.8)
# ----------------------------------------------------------------------------------------------
def subgroup_report(y, p, t, groups: pd.DataFrame, out_dir, tag):
    rows = []
    for col in groups.columns:
        for g in groups[col].dropna().unique():
            m = (groups[col] == g).values
            if m.sum() < 20 or len(np.unique(y[m])) < 2:
                continue
            r = metrics(y[m], p[m], t)
            r.update(attribute=col, group=g, n=int(m.sum()), prevalence=float(y[m].mean()))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"fairness_{tag}.csv"), index=False)
    for col, sub in df.groupby("attribute"):
        print(f"  equal-opportunity gap ({col}): {sub['Sensitivity'].max() - sub['Sensitivity'].min():.3f}")
    return df


# ----------------------------------------------------------------------------------------------
# 9. Main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dytective", help="path to Dyt-desktop.csv")
    ap.add_argument("--external", help="external dataset, e.g. Dyt-tablet.csv now or a Nigerian CSV later")
    ap.add_argument("--adapter", default="dytective", help="ADAPTERS key for the external dataset")
    ap.add_argument("--adapt", action="store_true",
                    help="also run local adaptation on the external data (Experiment 4, Section 3.3.4)")
    ap.add_argument("--synthetic", action="store_true", help="run on synthetic data (smoke test)")
    ap.add_argument("--k", type=int, default=30, help="RF-RFE features to keep (30 in the thesis)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--llm", action="store_true", help="include the LLM-embedding base learner")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--n", type=int, default=1200, help="synthetic sample size (smoke test only)")
    ap.add_argument("--no-tabpfn", action="store_true", help="leave TabPFN out")
    ap.add_argument("--skip-all-features", action="store_true",
                    help="skip the all-196-feature baselines (saves time; Table 4.10 then shows RF-RFE only)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    global FAST, NO_TABPFN
    FAST, NO_TABPFN = a.fast, a.no_tabpfn
    print("Checking that PyTorch and the tree libraries can run together...", flush=True)
    print("PyTorch safe:", torch_is_safe(), TORCH_STATUS["detail"], "| NVIDIA GPU:", gpu_available(),
          "| Apple GPU (MPS):", apple_gpu_available(), flush=True)
    os.makedirs(a.out, exist_ok=True)

    X, y = make_synthetic(n=a.n) if a.synthetic else load_dytective(a.dytective)
    print(f"Data: {X.shape[0]} records, {X.shape[1]} features, prevalence {y.mean():.3f}")

    learners, skipped = base_learners(fast=a.fast, use_llm=a.llm)
    print("Base learners:", list(learners), "| skipped:", skipped)

    models = {} if a.skip_all_features else {f"{n} (all features)": with_prep(clone(e), None)
                                               for n, e in learners.items()}
    models.update({f"{n} (RF-RFE k={a.k})": with_prep(clone(e), a.k) for n, e in learners.items()})
    models["Soft voting"] = build_voting(learners, a.k)
    models["Stack: RF meta (OOF)"] = build_stack(learners, a.k, meta="rf")
    models["Stack: LR meta (OOF, calibrated)"] = build_stack(learners, a.k, meta="lr")
    if a.fast:  # keep the smoke test short
        models = {m: v for m, v in models.items() if "all features" not in m}

    res, summ = nested_cv(models, X, y, repeats=1 if a.fast else a.repeats, out_dir=a.out)
    print("\nNested-CV summary (Tables 4.10 and 4.11):\n", summ.round(3).to_string())

    # significance: stack vs best single base learner across outer folds
    base_only = summ.loc[[m for m in summ.index if "Stack" not in m and "voting" not in m]]
    best = base_only["PR_AUC_mean"].idxmax()
    stack_name = "Stack: LR meta (OOF, calibrated)"
    a_ = res[res.model == stack_name].sort_values("outer_fold")["PR_AUC"]
    n_test = len(y) // 5
    sig, rows = {}, []
    for comp in [best, "Soft voting", "Stack: RF meta (OOF)"]:
        b_ = res[res.model == comp].sort_values("outer_fold")["PR_AUC"]
        t, pval = corrected_resampled_ttest(a_.values, b_.values, len(y) - n_test, n_test)
        rows.append({"comparison": f"{stack_name} vs {comp}", "mean_diff_PR_AUC": float(np.mean(a_.values - b_.values)),
                     "t": t, "p": pval})
        print(f"\nStack vs {comp}: mean PR-AUC difference {rows[-1]['mean_diff_PR_AUC']:+.4f}, "
              f"corrected resampled t = {t:.3f}, p = {pval:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "significance_tests.csv"), index=False)
    sig = {"best_base": best, "t": rows[0]["t"], "p": rows[0]["p"], "all": rows}

    # final model on all development data; threshold from OOF scores; meta-learner weights
    final, thr = fit_with_threshold(models[stack_name], X, y, inner_seed=SEED)
    meta_coefficients(final).to_csv(os.path.join(a.out, "meta_learner_coefficients.csv"))
    import joblib
    youden = LAST_YOUDEN["t"]
    joblib.dump({"model": final, "threshold": thr, "youden_threshold": youden, "features": list(X.columns),
                 "medians": X.median(numeric_only=True).to_dict(), "skill_groups": skill_group_map(list(X.columns)),
                 "created": time.strftime("%Y-%m-%d %H:%M")},
                os.path.join(a.out, "dysscreen_stack.joblib"))
    print(f"Final model saved. Threshold (sensitivity >= {TARGET_SENSITIVITY}): {thr:.4f} | Youden threshold: {youden:.4f}")
    shap_summary(final, X, X, a.out)

    ext, adapt_res = {}, {}
    if a.external:   # Experiment 3: zero-shot external validation (tablet data now; Nigerian data later)
        Xe, ye, ctx = load_dataset(a.external, a.adapter, schema_columns=list(X.columns))
        pe = final.predict_proba(Xe)[:, 1]
        ext = metrics(ye.values, pe, thr)
        # best single base learner, trained on all development data, for the DeLong comparison
        base_name = best.split(" (")[0]
        k_best = None if "all features" in best else a.k
        best_model = with_prep(clone(learners[base_name]), k_best)
        best_fitted, best_thr = fit_with_threshold(best_model, X, y, inner_seed=SEED)
        pb = best_fitted.predict_proba(Xe)[:, 1]
        ext_best = metrics(ye.values, pb, best_thr)
        auc_s, auc_b, z, p_dl = delong_test(ye.values, pe, pb)
        ext["best_base"] = best
        ext["best_base_metrics"] = ext_best
        ext["delong"] = {"auc_stack": auc_s, "auc_best_base": auc_b, "z": z, "p": p_dl}
        pd.DataFrame({"y": ye.values, "p_stack": pe, "p_best_base": pb}).to_csv(
            os.path.join(a.out, "external_predictions.csv"), index=False)
        print(f"DeLong test on external data: AUC stack {auc_s:.3f} vs {best} {auc_b:.3f}, z = {z:.2f}, p = {p_dl:.4f}")
        lo, hi = bootstrap_ci(ye.values, pe, thr)
        print(f"\nExternal validation on {os.path.basename(a.external)} (Table 4.13, zero-shot):")
        for kk in ["ROC_AUC", "PR_AUC", "Sensitivity", "Specificity", "Precision_PPV", "NPV"]:
            print(f"  {kk:14s} {ext[kk]:.3f}  (95% CI {lo[kk]:.3f}-{hi[kk]:.3f})")
        ext["ci95_low"], ext["ci95_high"] = lo, hi
        groups = ctx.copy()
        groups["Gender"] = Xe["Gender"].values
        groups["AgeGroup"] = pd.cut(Xe["Age"], [0, 9, 12, 99], labels=["7-9", "10-12", "13-17"]).astype(str)
        groups["Nativelang"] = Xe["Nativelang"].values
        subgroup_report(ye.values, pe, thr, groups, a.out, "external")

        if a.adapt:  # Experiment 4: local adaptation + learning curve (Section 3.3.4)
            print("\nLocal adaptation (Experiment 4):")
            stack = models[stack_name]
            rows = []
            outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
            for frac in ([0.25, 1.0] if a.fast else [0.1, 0.25, 0.5, 1.0]):
                for f, (tr, te) in enumerate(outer.split(Xe, ye)):
                    rng = np.random.default_rng(SEED + f)
                    yv = ye.values[tr]   # stratified subsample keeps the class ratio
                    tr_sub = np.concatenate([rng.choice(tr[yv == c], max(int((yv == c).sum() * frac), 1),
                                                        replace=False) for c in (0, 1)])
                    n_pos = int(ye.iloc[tr_sub].sum())
                    for mode in ["target only", "development + target"]:
                        if mode == "target only" and n_pos < MIN_POSITIVES_TARGET_ONLY:
                            print(f"  skip target-only at {frac:.0%}: {n_pos} positive cases "
                                  f"(< {MIN_POSITIVES_TARGET_ONLY} needed for nested stacking)")
                            continue
                        if mode == "target only":
                            Xt, yt = Xe.iloc[tr_sub], ye.iloc[tr_sub]
                        else:   # combine; target records up-weighted by duplication (x3)
                            Xt = pd.concat([X] + [Xe.iloc[tr_sub]] * 3)
                            yt = pd.concat([y] + [ye.iloc[tr_sub]] * 3)
                        fitted, t = fit_with_threshold(stack, Xt, yt, inner_seed=SEED + f)
                        p = fitted.predict_proba(Xe.iloc[te])[:, 1]
                        r = metrics(ye.iloc[te].values, p, t)
                        r.update(mode=mode, target_fraction=frac, fold=f)
                        rows.append(r)
            ad = pd.DataFrame(rows)
            ad.to_csv(os.path.join(a.out, "local_adaptation_folds.csv"), index=False)
            adapt_res = ad.groupby(["mode", "target_fraction"])[["ROC_AUC", "PR_AUC", "Sensitivity",
                                                                  "Specificity"]].mean()
            adapt_res.to_csv(os.path.join(a.out, "local_adaptation_learning_curve.csv"))
            print(adapt_res.round(3).to_string())
            adapt_res = adapt_res.reset_index().to_dict(orient="records")

    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump({"learners": list(learners), "skipped": skipped, "threshold": thr,
                   "youden_threshold": LAST_YOUDEN["t"], "significance": sig, "external": ext, "adaptation": adapt_res, "k": a.k}, fh, indent=2, default=float)
    print(f"\nAll outputs written to {a.out}/")


if __name__ == "__main__":
    main()
