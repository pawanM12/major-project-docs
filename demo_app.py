"""
Streamlit demo for THDOA-CAMGWO drug classification thesis.

Three tabs (B3DB, Ames, Dorothea) over pre-trained model bundles and
pre-sampled compound rows. Run with:

    streamlit run demo_app.py
"""
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")


st.set_page_config(page_title="Drug Activity Classification", layout="centered")
st.title("Drug Activity Classification")
st.caption("Hybrid metaheuristic feature selection across three drug discovery tasks")


@st.cache_resource
def load_b3db():
    bundle = joblib.load("demo_b3db_model.pkl")
    samples = pd.read_csv("demo_b3db_samples.csv")
    return bundle, samples


@st.cache_resource
def load_ames():
    bundle = joblib.load("demo_ames_model.pkl")
    samples = pd.read_csv("demo_ames_samples.csv")
    return bundle, samples


@st.cache_resource
def load_dorothea():
    bundle = joblib.load("demo_dorothea_model.pkl")
    X = np.load("demo_dorothea_samples_X.npy")
    meta = pd.read_csv("demo_dorothea_samples_meta.csv")
    return bundle, X, meta


def render_smiles_tab(name, label_active, label_inactive, description):
    if name == "b3db":
        bundle, samples = load_b3db()
    else:
        bundle, samples = load_ames()

    st.subheader(description.split(".")[0])
    st.caption(description)
    st.write(f"Features: {bundle['n_features']:,} Mordred descriptors")

    compound = st.selectbox("Select compound",
                            samples["compound_id"].tolist(),
                            key=f"sel_{name}")
    row = samples[samples["compound_id"] == compound].iloc[0]

    st.code(row["smiles"], language=None)

    if st.button("Predict", key=f"btn_{name}"):
        # Use feature_columns from bundle for exact ordering. Pass a single-row
        # DataFrame (not a bare numpy array) so LightGBM does not emit the
        # "X does not have valid feature names" warning.
        X = pd.DataFrame([row[bundle["feature_columns"]].values],
                         columns=bundle["feature_columns"]).astype(float)
        proba = float(bundle["model"].predict_proba(X)[0, 1])
        pred = label_active if proba > 0.5 else label_inactive
        true_label = label_active if int(row["true_label"]) == 1 else label_inactive

        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", pred)
        c2.metric("Confidence", f"{max(proba, 1 - proba):.0%}")
        c3.metric("True label", true_label)

        if pred == true_label:
            st.success("Prediction matches true label.")
        else:
            st.warning("Prediction does not match true label.")

        st.progress(proba)
        st.caption(f"P({label_active}) = {proba:.3f}")


def render_dorothea_tab():
    bundle, X_all, meta = load_dorothea()

    st.subheader("Thrombin Binding")
    st.caption("Predicts thrombin binding from binary structural features (NIPS 2003 Dorothea).")
    st.write(
        f"Features: {bundle['n_features']:,} of {bundle['n_total']:,} "
        f"({100 * bundle['n_features'] / bundle['n_total']:.1f}%)"
    )

    compound = st.selectbox("Select compound",
                            meta["compound_id"].tolist(),
                            key="sel_dorothea")
    idx = int(meta.index[meta["compound_id"] == compound].tolist()[0])

    st.caption(
        "(Dorothea source SMILES not available; binary structural features "
        "shown directly)"
    )

    if st.button("Predict", key="btn_dorothea"):
        X = X_all[idx:idx + 1]  # (1, 6393)
        proba = float(bundle["model"].predict_proba(X)[0, 1])
        pred = "Active (binds)" if proba > 0.5 else "Inactive"
        true_label = "Active (binds)" if int(meta.iloc[idx]["true_label"]) == 1 else "Inactive"

        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", pred)
        c2.metric("Confidence", f"{max(proba, 1 - proba):.0%}")
        c3.metric("True label", true_label)

        if pred == true_label:
            st.success("Prediction matches true label.")
        else:
            st.warning("Prediction does not match true label.")

        st.progress(proba)
        st.caption(f"P(Active) = {proba:.3f}")


tab1, tab2, tab3 = st.tabs(["BBB Permeability", "Ames Mutagenicity", "Thrombin Binding"])

with tab1:
    render_smiles_tab(
        "b3db", "Permeable", "Non-permeable",
        "Predicts blood-brain barrier permeability from Mordred descriptors.",
    )

with tab2:
    render_smiles_tab(
        "ames", "Mutagenic", "Non-mutagenic",
        "Predicts mutagenicity (Ames bacterial reverse mutation assay) from Mordred descriptors.",
    )

with tab3:
    render_dorothea_tab()


st.markdown("---")
st.caption(
    "Hybrid THDOA-CAMGWO feature selection. Three drug discovery datasets "
    "spanning two orders of magnitude in feature dimensionality."
)
