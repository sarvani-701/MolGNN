
import pandas as pd
import torch

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from torch_geometric.data import Batch

from src.molecule_graph import smiles_to_graph
from src.models.esol.gat_model import ESOLGAT
from src.models.tox21.gat_model import Tox21GAT


class ModelManager:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading models on: {self.device}")

        # Load ESOL model
        self.esol_model = ESOLGAT().to(self.device)

        self.esol_model.load_state_dict(
            torch.load(
                "models/esol_gat.pth",
                map_location=self.device,
                weights_only=True
            )
        )

        self.esol_model.eval()

        # Load three Tox21 models
        self.tox21_models = []

        checkpoints = [
            "models/tox21_gat_seed_42.pth",
            "models/tox21_gat_seed_123.pth",
            "models/tox21_gat_seed_2025.pth"
        ]

        for checkpoint in checkpoints:
            model = Tox21GAT().to(self.device)

            model.load_state_dict(
                torch.load(
                    checkpoint,
                    map_location=self.device,
                    weights_only=True
                )
            )

            model.eval()
            self.tox21_models.append(model)

        # Load the original Tox21 training SMILES
        df = pd.read_csv("data/tox21_cleaned.csv")

        train_indices = torch.load(
            "data/tox21_train_indices.pt",
            map_location="cpu",
            weights_only=True
        )

        if isinstance(train_indices, torch.Tensor):
            train_indices = train_indices.tolist()

        self.tox21_train_smiles = (
            df.iloc[train_indices]["SMILES"]
            .dropna()
            .tolist()
        )

        # Create Morgan fingerprints
        self.morgan_generator = (
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=2048
            )
        )

        self.tox21_train_fingerprints = []

        for smiles in self.tox21_train_smiles:
            mol = Chem.MolFromSmiles(smiles)

            if mol is not None:
                fingerprint = self.morgan_generator.GetFingerprint(mol)
                self.tox21_train_fingerprints.append(fingerprint)

        print(
            f"Loaded {len(self.tox21_train_fingerprints)} "
            "Tox21 training fingerprints."
        )

        # Load the original ESOL training SMILES
        esol_df = pd.read_csv("data/esol_cleaned.csv")

        esol_train_indices = torch.load(
            "data/esol_train_indices.pt",
            map_location="cpu",
            weights_only=True
        )

        if isinstance(esol_train_indices, torch.Tensor):
            esol_train_indices = esol_train_indices.tolist()

        self.esol_train_smiles = (
            esol_df.iloc[esol_train_indices]["SMILES"]
            .dropna()
            .tolist()
        )

        # Create Morgan fingerprints for ESOL training molecules
        self.esol_train_fingerprints = []

        for smiles in self.esol_train_smiles:
            mol = Chem.MolFromSmiles(smiles)

            if mol is not None:
                fingerprint = self.morgan_generator.GetFingerprint(mol)
                self.esol_train_fingerprints.append(fingerprint)

        print(
            f"Loaded {len(self.esol_train_fingerprints)} "
            "ESOL training fingerprints."
        )

        print("All MolGNN models loaded successfully.")

    def predict_esol(self, smiles):
        graph = smiles_to_graph(smiles)

        batch = Batch.from_data_list([graph]).to(self.device)

        with torch.no_grad():
            prediction = self.esol_model(batch)

        return float(prediction.item())


    def calculate_esol_structural_familiarity(self, smiles):
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError("Invalid SMILES string")

        fingerprint = self.morgan_generator.GetFingerprint(mol)

        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint,
            self.esol_train_fingerprints
        )

        max_similarity = max(similarities) if similarities else 0.0

        if max_similarity >= 0.70:
            familiarity = "High"
        elif max_similarity >= 0.40:
            familiarity = "Moderate"
        else:
            familiarity = "Low"

        return {
            "max_training_similarity": float(max_similarity),
            "structural_familiarity": familiarity
        }


    def calculate_structural_familiarity(self, smiles):
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError("Invalid SMILES string")

        fingerprint = self.morgan_generator.GetFingerprint(mol)

        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint,
            self.tox21_train_fingerprints
        )

        max_similarity = max(similarities) if similarities else 0.0

        if max_similarity >= 0.70:
            familiarity = "High"
        elif max_similarity >= 0.40:
            familiarity = "Moderate"
        else:
            familiarity = "Low"

        return {
            "max_training_similarity": float(max_similarity),
            "structural_familiarity": familiarity
        }

    def predict_tox21(self, smiles):
        graph = smiles_to_graph(smiles)

        batch = Batch.from_data_list([graph]).to(self.device)

        all_predictions = []

        with torch.no_grad():
            for model in self.tox21_models:
                logits = model(batch)
                probabilities = torch.sigmoid(logits)
                all_predictions.append(probabilities.cpu())

        predictions = torch.stack(all_predictions)

        mean_predictions = predictions.mean(dim=0).squeeze(0)
        prediction_std = predictions.std(dim=0).squeeze(0)

        average_std = float(prediction_std.mean().item())

        if average_std <= 0.05:
            model_agreement = "High"
        elif average_std <= 0.10:
            model_agreement = "Moderate"
        else:
            model_agreement = "Low"

        familiarity = self.calculate_structural_familiarity(smiles)

        return {
            "mean": mean_predictions.tolist(),
            "std": prediction_std.tolist(),
            "average_prediction_std": average_std,
            "model_agreement": model_agreement,
            **familiarity
        }


model_manager = ModelManager()
