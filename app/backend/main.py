
import base64
import importlib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rdkit import Chem

rdMolDraw2D = importlib.import_module("rdkit.Chem.Draw").rdMolDraw2D

from app.backend.model_manager import model_manager
from src.models.tox21.predict_tox21 import ASSAYS
from src.modifications.molecule_generator import generate_modifications

# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="MolGNN API",
    description="Graph Neural Network API for molecular property prediction",
    version="1.0.0"
)


# --------------------------------------------------
# CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Request model
# --------------------------------------------------

class MoleculeRequest(BaseModel):
    smiles: str


# --------------------------------------------------
# SMILES validation
# --------------------------------------------------

def validate_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid SMILES string"
        )

    return Chem.MolToSmiles(mol)


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to MolGNN API",
        "status": "running"
    }


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Molecule validation endpoint
# --------------------------------------------------

@app.post("/validate")
def validate_molecule(request: MoleculeRequest):
    canonical_smiles = validate_smiles(request.smiles)
    mol = Chem.MolFromSmiles(canonical_smiles)

    return {
        "valid": True,
        "smiles": canonical_smiles,
        "num_atoms": mol.GetNumAtoms()
    }


# --------------------------------------------------
# ESOL solubility prediction
# --------------------------------------------------


@app.post("/predict/esol")
def predict_esol(request: MoleculeRequest):
    canonical_smiles = validate_smiles(request.smiles)

    try:
        prediction = model_manager.predict_esol(canonical_smiles)

        familiarity = model_manager.calculate_esol_structural_familiarity(
            canonical_smiles
        )

        return {
            "smiles": canonical_smiles,
            "predicted_logS": float(prediction),
            "unit": "LogS",
            "reliability": {
                "max_training_similarity": familiarity["max_training_similarity"],
                "structural_familiarity": familiarity["structural_familiarity"]
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"ESOL prediction failed: {str(error)}"
        )


# --------------------------------------------------
# Tox21 toxicity prediction
# --------------------------------------------------


@app.post("/predict/tox21")
def predict_tox21(request: MoleculeRequest):
    canonical_smiles = validate_smiles(request.smiles)

    try:
        predictions = model_manager.predict_tox21(canonical_smiles)

        return {
            "smiles": canonical_smiles,
            "assays": {
                assay: {
                    "probability": float(probability),
                    "prediction_std": float(std)
                }
                for assay, probability, std in zip(
                    ASSAYS,
                    predictions["mean"],
                    predictions["std"]
                )
            },
            "model_count": len(model_manager.tox21_models),
            "reliability": {
                "max_training_similarity": predictions["max_training_similarity"],
                "structural_familiarity": predictions["structural_familiarity"],
                "average_prediction_std": predictions["average_prediction_std"],
                "model_agreement": predictions["model_agreement"]
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Tox21 prediction failed: {str(error)}"
        )


# --------------------------------------------------
# RDKit molecular structure visualization
# --------------------------------------------------


@app.post("/visualize")
def visualize_molecule(request: MoleculeRequest):
    canonical_smiles = validate_smiles(request.smiles)
    mol = Chem.MolFromSmiles(canonical_smiles)

    try:
        drawer = rdMolDraw2D.MolDraw2DCairo(800, 500)
        options = drawer.drawOptions()

        # Dark MolGNN background
        options.setBackgroundColour((0.035, 0.055, 0.10))

        # Bright, high-contrast atom colours
        options.setAtomPalette({
            6: (0.75, 0.88, 1.0),   # Carbon: light blue
            8: (1.0, 0.25, 0.25),   # Oxygen: red
            7: (0.30, 0.65, 1.0),   # Nitrogen: blue
            9: (0.40, 0.90, 0.55),  # Fluorine: green
            16: (1.0, 0.75, 0.25),  # Sulfur: gold
            17: (0.35, 0.85, 0.45)  # Chlorine: green
        })

        options.bondLineWidth = 4
        options.padding = 0.12
        options.fixedFontSize = 30
        options.addAtomIndices = False

        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()

        image_bytes = drawer.GetDrawingText()

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        return {
            "smiles": canonical_smiles,
            "structure_image": (
                f"data:image/png;base64,{image_base64}"
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Molecule visualization failed: {str(error)}"
        )

# --------------------------------------------------
# Molecular modification and candidate evaluation
# --------------------------------------------------

@app.post("/modify")
def modify_molecule(request: MoleculeRequest):
    canonical_smiles = validate_smiles(request.smiles)

    try:
        candidates = generate_modifications(canonical_smiles)

        results = []

        # Evaluate the original molecule
        original_esol = model_manager.predict_esol(canonical_smiles)
        original_tox21 = model_manager.predict_tox21(canonical_smiles)

        for candidate in candidates:
            candidate_esol = model_manager.predict_esol(candidate)
            candidate_tox21 = model_manager.predict_tox21(candidate)

            esol_familiarity = (
                model_manager.calculate_esol_structural_familiarity(candidate)
            )

            esol_change = candidate_esol - original_esol

            assay_results = {}

            for assay, original_probability, candidate_probability in zip(
                ASSAYS,
                original_tox21["mean"],
                candidate_tox21["mean"]
            ):
                assay_results[assay] = {
                    "original_probability": float(original_probability),
                    "modified_probability": float(candidate_probability),
                    "change": float(
                        candidate_probability - original_probability
                    )
                }

            results.append({
                "smiles": candidate,
                "predicted_logS": float(candidate_esol),
                "logS_change": float(esol_change),
                "esol_reliability": {
                    "max_training_similarity": esol_familiarity[
                        "max_training_similarity"
                    ],
                    "structural_familiarity": esol_familiarity[
                        "structural_familiarity"
                    ]
                },
                "tox21_reliability": {
                    "max_training_similarity": candidate_tox21[
                        "max_training_similarity"
                    ],
                    "structural_familiarity": candidate_tox21[
                        "structural_familiarity"
                    ],
                    "average_prediction_std": candidate_tox21[
                        "average_prediction_std"
                    ],
                    "model_agreement": candidate_tox21[
                        "model_agreement"
                    ]
                },
                "assays": assay_results
            })

        return {
            "original_smiles": canonical_smiles,
            "original_predicted_logS": float(original_esol),
            "candidate_count": len(results),
            "candidates": results,
            "disclaimer": (
                "Predictions are computational estimates, not experimental "
                "evidence of improved properties, safety, or synthesizability."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Molecular modification failed: {str(error)}"
        )
