
import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import Descriptors

# Load original Tox21 dataset
df = pd.read_csv("data/tox21.csv")

# All 12 Tox21 assay endpoints
target_columns = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
]

# Generate molecular descriptors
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


# Generate descriptors for every molecule
features = df["SMILES"].apply(get_descriptors)

# Remove invalid molecules
valid_mask = features.notna()

df = df.loc[valid_mask].copy()
features = features.loc[valid_mask]

feature_df = pd.DataFrame(features.tolist(), index=df.index)

# Extract all 12 assay results
assays = df[target_columns]

# At least one positive assay = Toxic (1)
has_positive = assays.eq(1).any(axis=1)

# All 12 negative assays = Non-Toxic (0)
all_negative = assays.eq(0).all(axis=1)

# Initialize unknown labels
target = pd.Series(np.nan, index=df.index)

target.loc[has_positive] = 1
target.loc[all_negative] = 0

# Add target column
feature_df["Target"] = target

# Save generated features
feature_df.to_csv("data/features.csv", index=False)

print("Feature generation completed!")

print("\nDataset shape:", feature_df.shape)

print("\nTarget distribution:")
print(feature_df["Target"].value_counts(dropna=False))

print("\nMissing targets:", feature_df["Target"].isna().sum())

print("\nFirst five rows:")
print(feature_df.head())
