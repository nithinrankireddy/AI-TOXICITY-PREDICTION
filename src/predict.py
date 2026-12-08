
import joblib
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors

# Load trained model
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


smiles = input("Enter SMILES: ").strip()

if not smiles:
    print("Please enter a SMILES string.")

else:
    desc = get_descriptors(smiles)

    if desc is None:
        print("Invalid SMILES.")

    else:
        sample = pd.DataFrame([desc])[feature_names]

        probability = model.predict_proba(sample)[0][1]

        print("\nToxicity Probability:", f"{probability * 100:.4f}%")
        print("Selected Threshold:", round(threshold, 4))

        if probability >= threshold:
            print("Prediction: TOXIC")
        else:
            print("Prediction: NON-TOXIC")

        print("\nNote: This is a Tox21 assay-based screening prediction.")
        print("It does not establish overall human toxicity or drug safety.")
    