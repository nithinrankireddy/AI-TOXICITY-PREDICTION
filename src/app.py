\
import streamlit as st
import joblib
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors

st.set_page_config(
    page_title="AI Toxicity Predictor",
    page_icon="🧪",
    layout="centered"
)

st.title("🧪 AI Toxicity Prediction System")

st.write(
    "Enter a molecule's SMILES representation "
    "to predict its Tox21-based toxicity screening result."
)

st.divider()

# Load model
model_data = joblib.load("model/toxicity_model.pkl")

model = model_data["model"]
threshold = model_data["threshold"]
feature_names = model_data["features"]


def get_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotBonds": Descriptors.NumRotatableBonds(mol),
        "RingCount": Descriptors.RingCount(mol)
    }


smiles = st.text_input(
    "Enter SMILES",
    placeholder="Example: CCO"
)

if st.button("Predict", type="primary"):

    if not smiles.strip():

        st.warning("Please enter a SMILES string.")

    else:

        desc = get_descriptors(smiles)

        if desc is None:

            st.error("Invalid SMILES. Please enter a valid molecule.")

        else:

            sample = pd.DataFrame([desc])[feature_names]

            probability = model.predict_proba(sample)[0][1]

            st.subheader("Prediction Results")

            st.metric(
                "Toxicity Probability",
                f"{probability * 100:.4f}%"
            )

            st.progress(float(probability))

            st.write(f"**Selected Threshold:** {threshold:.3f}")

            if probability >= threshold:

                st.error("🔴 Prediction: TOXIC")

            else:

                st.success("🟢 Prediction: NON-TOXIC")

            with st.expander("View Molecular Descriptors"):

                st.dataframe(
                    pd.DataFrame([desc]),
                    hide_index=True
                )

            st.info(
                "This is a Tox21 assay-based screening prediction. "
                "It does not establish overall human toxicity "
                "or guarantee that a molecule is safe."
            )
