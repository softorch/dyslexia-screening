"""
app.py - Streamlit interface for testing the trained dyslexia screening model
==============================================================================
Thesis: "An Ensembled Machine Learning Model for Early Detection of Dyslexia" (Nwogu), Section 3.7.

The interface loads the saved stacked ensemble (results/dysscreen_stack.joblib produced by
revised_experiments.py) and lets a user:
  * screen one pupil (a record picked from a CSV file, e.g. Dyt-tablet.csv, or a one-row upload),
  * screen many pupils at once from a CSV file and download the results,
  * see the risk probability, the risk band and the skill groups that contributed most to the risk.

It is a test harness for how the model interacts with users, not a school information system.

Run (from the project folder, with revised_experiments.py in the same folder):
    pip install streamlit
    streamlit run app.py
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

# revised_experiments is imported first: it loads XGBoost/LightGBM before PyTorch (macOS fix)
# and defines the classes and functions the saved model needs in order to be loaded.
import revised_experiments as R

try:
    import streamlit as st
except ImportError:          # the core functions below can be used and tested without Streamlit
    st = None

DISCLAIMER = ("This is a screening estimate of the risk of reading difficulty that needs further "
              "assessment by a qualified professional. It is not a diagnosis of dyslexia.")
BAND_TEXT = {"High": "Risk of reading difficulty: further assessment recommended.",
             "Moderate": "Some indicators of risk: monitor the pupil and consider re-screening.",
             "Low": "No indication of risk at this time."}
BAND_COLOUR = {"High": "#C0392B", "Moderate": "#D68910", "Low": "#1E8449"}


# ---------------------------------------------------------------------------------------------
# Core functions (no Streamlit)
# ---------------------------------------------------------------------------------------------
def load_bundle(source) -> dict:
    """Load the saved model bundle from a path or a file-like object.

    The experiment script saves the model while running as __main__, so pickle looks for
    __main__.to_logit and __main__.LLMEmbeddingClassifier; they are provided here."""
    import __main__
    import joblib
    for name in ("to_logit", "LLMEmbeddingClassifier"):
        if not hasattr(__main__, name):
            setattr(__main__, name, getattr(R, name))
    bundle = joblib.load(source)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("This file is not a model saved by revised_experiments.py.")
    bundle.setdefault("skill_groups", R.skill_group_map(bundle["features"]))
    bundle.setdefault("medians", None)          # older bundles: medians are taken from the data
    bundle.setdefault("youden_threshold", None)
    return bundle


def read_table(source) -> pd.DataFrame:
    """Read a CSV that may use ';' or ',' as separator and ',' as decimal mark (Dytective files)."""
    raw = source.read() if hasattr(source, "read") else open(source, "rb").read()
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    first = text.splitlines()[0] if text else ""
    sep = ";" if first.count(";") > first.count(",") else ","
    decimal = "," if sep == ";" else "."
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    df.columns = [c.strip() for c in df.columns]
    return df


def prepare(df: pd.DataFrame, bundle: dict, adapter: str = "dytective"):
    """Map an uploaded table to the model's schema with the same adapter logic as the pipeline.
    Returns (X, y or None, number of schema columns missing from the upload)."""
    cfg = R.ADAPTERS[adapter]
    df = df.rename(columns=cfg.get("rename", {})).copy()
    y = None
    if cfg["label"] in df.columns:
        y = df[cfg["label"]].astype(str).str.strip().str.lower().isin(cfg["positive"]).astype(int)
        df = df.drop(columns=[cfg["label"]])
    for col, m in cfg.get("binary", {}).items():
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().map(m)
    df = df.drop(columns=[c for c in cfg.get("context", []) if c in df.columns])
    X = df.apply(pd.to_numeric, errors="coerce")
    missing = [c for c in bundle["features"] if c not in X.columns]
    X = X.reindex(columns=bundle["features"])
    return X, y, len(missing)


NUMBER_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
LEARNER_NAMES = {"RF": "Random Forest", "ET": "Extra Trees", "LLM-embed": "an LLM-embedding classifier"}


def learner_names(bundle: dict) -> list:
    """Names of the base learners actually inside the saved stacked model."""
    try:
        m = bundle["model"]
        m = m.steps[-1][1] if hasattr(m, "steps") else m                 # Pipeline -> last step
        m = getattr(m, "estimator", m)                                     # CalibratedClassifierCV -> stack
        return [LEARNER_NAMES.get(n, n) for n, _ in m.estimators]
    except Exception:  # noqa: BLE001
        return []


def empty_share(X: pd.DataFrame) -> float:
    """Share of empty values in the model's input columns that are present in the file."""
    return float(X.isna().values.mean()) if X.size else 0.0


def risk_band(p: float, t: float, low_fraction: float = 0.5) -> str:
    """High: p >= t; Moderate: low_fraction*t <= p < t; Low: p < low_fraction*t (Table 3.6)."""
    if p >= t:
        return "High"
    if p >= low_fraction * t:
        return "Moderate"
    return "Low"


def predict(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(X)[:, 1]


def explain(bundle: dict, x: pd.DataFrame, reference: pd.Series | None = None) -> pd.DataFrame:
    """Skill-group occlusion: replace one skill group's features with typical (median) values and
    measure the drop in predicted risk. A positive contribution means the pupil's results in that
    group raised the risk."""
    med = pd.Series(bundle["medians"]) if bundle.get("medians") else reference
    if med is None:
        raise ValueError("No reference values available for the explanation.")
    x = x.astype(float)
    base = float(predict(bundle, x)[0])
    rows = []
    for group, cols in bundle["skill_groups"].items():
        cols = [c for c in cols if c in x.columns]
        if not cols:
            continue
        x_ref = x.copy()
        x_ref.loc[:, cols] = med.reindex(cols).values
        rows.append({"Skill group": group, "Contribution to risk": base - float(predict(bundle, x_ref)[0])})
    out = pd.DataFrame(rows).sort_values("Contribution to risk", ascending=False).reset_index(drop=True)
    return out


def screen_table(bundle: dict, X: pd.DataFrame, low_fraction: float, ids=None) -> pd.DataFrame:
    p = predict(bundle, X)
    t = bundle["threshold"]
    out = pd.DataFrame({"Record": ids if ids is not None else np.arange(1, len(X) + 1),
                        "Risk probability": np.round(p, 4)})
    out["Risk band"] = [risk_band(v, t, low_fraction) for v in p]
    return out


# ---------------------------------------------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------------------------------------------
def _band_box(band: str, p: float):
    st.markdown(
        f"<div style='padding:14px;border-radius:8px;background:{BAND_COLOUR[band]}1A;"
        f"border-left:6px solid {BAND_COLOUR[band]}'><b style='font-size:1.3em;color:{BAND_COLOUR[band]}'>"
        f"{band} risk</b> &nbsp; (probability {p:.1%})<br>{BAND_TEXT[band]}</div>", unsafe_allow_html=True)


def run_app():
    st.set_page_config(page_title="Nwogu, PhD: Dyslexia screening model", layout="wide")
    st.title("Nwogu, PhD: Dyslexia Screening Model")
    st.caption("Stacked ensemble model (Nwogu, PhD thesis). " + DISCLAIMER+ "Contact Us via websoftorch@gmail.com")
    st.warning("Research prototype. The model was trained on Spanish-language data (Dytective) and has not been "
               "validated on Nigerian children; do not use its results to make decisions about individual pupils. "
               "Do not upload names or other identifying details: use anonymised game results only. "
               "Uploaded files are processed in memory and are not stored.")

    @st.cache_resource(show_spinner="Loading the model…")
    def cached_bundle(path):
        return load_bundle(path)

    with st.sidebar:
        st.header("Model")
        path = st.text_input("Model file", "results/dysscreen_stack.joblib")
        if not os.path.exists(path):
            st.error(f"Model file not found: {path}. Run revised_experiments.py first, or correct the path.")
            st.stop()
        try:
            bundle = cached_bundle(path)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load the model: {e}")
            st.stop()
        t = bundle["threshold"]
        st.success("Model loaded")
        st.write(f"Decision threshold *t*: **{t:.4f}**")
        if bundle.get("youden_threshold") is not None:
            st.write(f"Youden threshold (for reference): {bundle['youden_threshold']:.4f}")
        st.write(f"Input features: {len(bundle['features'])}")
        if bundle.get("created"):
            st.write(f"Trained: {bundle['created']}")
        st.header("Risk bands")
        low_fraction = st.slider("Lower boundary of the Moderate band (fraction of t)", 0.2, 0.9, 0.5, 0.05)
        st.markdown(f"- **High**: p ≥ {t:.3f}\n- **Moderate**: {low_fraction * t:.3f} ≤ p < {t:.3f}\n"
                    f"- **Low**: p < {low_fraction * t:.3f}")
        adapter = st.selectbox("Data format (adapter)", list(R.ADAPTERS), index=0,
                               help="'dytective' for Dyt-desktop.csv / Dyt-tablet.csv; other entries map other formats.")

    tab1, tab2, tab3 = st.tabs(["Screen one pupil", "Screen a group of pupils", "About the model"])

    with tab1:
        st.subheader("Screen one pupil")
        src = st.radio("Source of the pupil's results",
                       ["Pick a record from a CSV file (e.g. Dyt-tablet.csv)", "Upload one pupil's CSV (one row)"])
        upload = st.file_uploader("CSV file", type=["csv"], key="single")
        default_file = next((f for f in ("Dyt-tablet.csv", "Dyt-desktop.csv") if os.path.exists(f)), None)
        data = None
        if upload is not None:
            data = read_table(upload)
        elif default_file and src.startswith("Pick"):
            st.info(f"Using {default_file} from the project folder.")
            data = read_table(default_file)
        else:
            st.info("Upload a CSV file to screen a pupil.")
        if data is not None:
            X_all, y_all, n_missing = prepare(data, bundle, adapter)
            if empty_share(X_all) > 0:
                st.warning(f"{empty_share(X_all):.1%} of the values in this file are empty (for example, test levels "
                           "not taken); they are filled with typical values inside the model.")
            if n_missing:
                st.warning(f"{n_missing} of the model's {len(bundle['features'])} features are not in this file; "
                           "they are filled with typical values inside the model.")
            row = 0
            if src.startswith("Pick") and len(X_all) > 1:
                row = int(st.number_input(f"Record number (1–{len(X_all)})", 1, len(X_all), 1)) - 1
            x = X_all.iloc[[row]]
            if st.button("Screen this pupil", type="primary"):
                with st.spinner("Running the model…"):
                    p = float(predict(bundle, x)[0])
                    band = risk_band(p, t, low_fraction)
                c1, c2 = st.columns([1, 1])
                with c1:
                    _band_box(band, p)
                    if {"Gender", "Age", "Nativelang"} <= set(x.columns):
                        demo = x[["Gender", "Age", "Nativelang"]].iloc[0]
                        if demo.notna().all():
                            st.write(f"Age: {demo['Age']:.0f} · Sex: {'male' if demo['Gender'] == 1 else 'female'} · "
                                     f"Tested in native language: {'yes' if demo['Nativelang'] == 1 else 'no'}")
                    if y_all is not None:
                        st.caption(f"Recorded label in the file: {'dyslexia' if y_all.iloc[row] == 1 else 'no dyslexia'} "
                                   "(shown for testing only).")
                with c2:
                    with st.spinner("Explaining the result…"):
                        ref = None if bundle.get("medians") else X_all.median(numeric_only=True)
                        ex = explain(bundle, x, ref)
                    st.markdown("**Skill groups that contributed most to the risk**")
                    st.bar_chart(ex.set_index("Skill group")["Contribution to risk"])
                    top = ex[ex["Contribution to risk"] > 0].head(3)["Skill group"].tolist()
                    if top:
                        st.write("Main contributors: " + "; ".join(top) + ".")
                st.caption(DISCLAIMER)

    with tab2:
        st.subheader("Screen a group of pupils")
        up = st.file_uploader("CSV file with one row per pupil", type=["csv"], key="batch")
        if up is not None:
            data = read_table(up)
            X, y, n_missing = prepare(data, bundle, adapter)
            if empty_share(X) > 0:
                st.warning(f"{empty_share(X):.1%} of the values in this file are empty; they are filled with typical values.")
            if n_missing:
                st.warning(f"{n_missing} model features are missing from the file and are filled with typical values.")
            with st.spinner(f"Screening {len(X)} pupils…"):
                res = screen_table(bundle, X, low_fraction)
            counts = res["Risk band"].value_counts().reindex(["High", "Moderate", "Low"]).fillna(0).astype(int)
            c1, c2, c3 = st.columns(3)
            c1.metric("High risk", counts["High"]); c2.metric("Moderate risk", counts["Moderate"]); c3.metric("Low risk", counts["Low"])
            if y is not None:
                res["Recorded label"] = y.values
                pred_pos = (res["Risk probability"] >= t).astype(int)
                tp = int(((pred_pos == 1) & (y == 1)).sum()); fn = int(((pred_pos == 0) & (y == 1)).sum())
                tn = int(((pred_pos == 0) & (y == 0)).sum()); fp = int(((pred_pos == 1) & (y == 0)).sum())
                st.info(f"The file contains labels, so performance at t is shown for testing: sensitivity "
                        f"{tp / max(tp + fn, 1):.3f}, specificity {tn / max(tn + fp, 1):.3f} "
                        f"(TP {tp}, FN {fn}, TN {tn}, FP {fp}).")
            st.dataframe(res, use_container_width=True, hide_index=True)
            st.download_button("Download results (CSV)", res.to_csv(index=False).encode(), "screening_results.csv", "text/csv")
            st.caption(DISCLAIMER)

    with tab3:
        st.subheader("About the model")
        names = learner_names(bundle)
        if names:
            listed = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
            learners = f"{NUMBER_WORDS.get(len(names), len(names))} base learners ({listed})"
        else:
            learners = "Several base learners"
        st.markdown(
            f"The model is a stacked ensemble. {learners} each estimate the risk; a calibrated "
            "logistic-regression meta-learner, trained only on out-of-fold predictions, combines them into one "
            "probability. The threshold *t* was chosen on training data so that at least 85% of children with "
            "dyslexia are flagged.")
        st.markdown("**Risk bands**")
        st.table(pd.DataFrame({"Band": ["High", "Moderate", "Low"],
                               "Rule": [f"p ≥ {t:.3f}", f"{low_fraction * t:.3f} ≤ p < {t:.3f}", f"p < {low_fraction * t:.3f}"],
                               "Meaning": [BAND_TEXT["High"], BAND_TEXT["Moderate"], BAND_TEXT["Low"]]}))
        with st.expander("Skill groups and features used by the explanation"):
            st.json({g: c for g, c in bundle["skill_groups"].items()})


def _in_streamlit() -> bool:
    if st is None:
        return False
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:  # noqa: BLE001
        return False


if _in_streamlit():
    run_app()
