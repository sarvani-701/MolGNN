# MolGNN — Molecular Property Prediction Using Graph Neural Networks

**MolGNN** is a machine learning-based molecular analysis platform that predicts chemical properties and evaluates potential toxicity using Graph Neural Networks (GNNs).

The project integrates molecular structure processing, deep learning models, and an interactive web interface to provide insights into molecular solubility and toxicity.

---

## Overview

Understanding molecular properties is an important part of computational drug discovery and toxicological screening.

MolGNN explores this problem through two complementary prediction tasks:

- **ESOL Regression:** Predicts aqueous molecular solubility.
- **Tox21 Classification:** Predicts potential activity across 12 toxicity-related biological assays.

The application accepts molecular structures in SMILES format, processes them into molecular graphs, and generates predictions using trained deep learning models.

## Key Features

- SMILES-based molecular input.
- Molecular structure validation using RDKit.
- Molecular structure visualization.
- ESOL-based solubility prediction.
- Tox21 predictions across 12 biological assays.
- Graph Neural Network-based molecular learning.
- Ensemble prediction analysis.
- Structural familiarity assessment using Morgan fingerprints and Tanimoto similarity.
- Model agreement and prediction variability indicators.
- Analysis history stored locally in the browser.
- Interactive React-based dashboard.

## Machine Learning Models

### 1. ESOL — Molecular Solubility Prediction

The ESOL model performs regression to estimate aqueous solubility.

**Dataset:** ESOL (Delaney) dataset.

**Task:** Predict the logarithmic aqueous solubility of a molecule (LogS).

**Output:** A continuous numerical prediction.

The molecular structure is converted into a graph representation containing:

- Atom features.
- Bond connectivity.
- Bond features.

The graph is passed through the trained GNN regression model to generate the predicted LogS value.

### 2. Tox21 — Toxicity Prediction

The Tox21 model performs multi-task binary classification across 12 biological assays.

**Dataset:** Tox21.

**Task:** Predict the probability of activity for each toxicity-related assay.

The 12 assays are:

| Nuclear Receptor Pathways | Stress Response Pathways |
|---|---|
| NR-AR | SR-ARE |
| NR-AR-LBD | SR-ATAD5 |
| NR-AhR | SR-HSE |
| NR-ER | SR-MMP |
| NR-ER-LBD | SR-p53 |
| NR-Aromatase | |
| NR-PPAR-gamma | |

The model produces a probability for each assay, allowing the application to examine different biological activity patterns.

### 3. Ensemble Prediction and Reliability

MolGNN incorporates three Tox21 model predictions to examine prediction consistency.

The application calculates:

- Mean prediction across models.
- Prediction standard deviation.
- Model agreement.
- Maximum training-set structural similarity.

Morgan fingerprints and Tanimoto similarity are used to estimate how structurally familiar an input molecule is relative to the training data.

**Important:** These reliability indicators are exploratory measures. They are not calibrated confidence probabilities and do not guarantee prediction accuracy.

---

## Technology Stack

### Machine Learning and Backend
- Python
- PyTorch
- PyTorch Geometric
- RDKit
- NumPy
- Pandas
- Scikit-learn

### Frontend
- React
- Vite
- JavaScript
- Framer Motion
- Lucide React
- CSS

### Development Tools
- Visual Studio Code
- Git
- GitHub
- PowerShell

---

## Project Architecture

The application consists of two main parts.

### Backend

The backend is responsible for:

1. Receiving molecular input.
2. Validating SMILES strings.
3. Converting molecules into graph representations.
4. Loading trained model checkpoints.
5. Generating ESOL predictions.
6. Generating Tox21 predictions.
7. Calculating structural similarity and reliability indicators.
8. Returning prediction results to the frontend.

### Frontend

The React frontend provides:

- Dashboard
- Molecule input
- Molecular structure visualization
- Solubility results
- Toxicity results
- Prediction reliability indicators
- Analysis history
- Molecule design interface
- Project information

---

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible project-supported version.
- Node.js and npm.
- Git.
- A Windows, Linux, or macOS development environment.

### 1. Clone the repository

```bash
git clone https://github.com/sarvani-701/MolGNN.git
cd MolGNN
```

### 2. Set up the Python environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install the Python dependencies using the project's dependency file:

```bash
pip install -r requirements.txt
```

### 3. Set up the frontend

```bash
cd frontend
npm install
```

Start the Vite development server:

```bash
npm run dev
```

### 4. Start the backend

Open another terminal at the project root, activate the virtual environment, and start the backend using the project's configured application entry point.

---

## Model Evaluation

The models are evaluated using task-appropriate metrics.

**ESOL Regression**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

**Tox21 Classification**
- ROC-AUC
- Average Precision (AP)

The Tox21 task contains class imbalance and missing assay labels, so performance should be evaluated separately for each assay.

---

## Repository Structure

```text
MolGNN/
│
├── app/
│   └── backend/
│       └── model_manager.py
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── services/
│   └── package.json
│
├── data/
│   ├── tox21_train.pt
│   ├── tox21_val.pt
│   └── tox21_test.pt
│
├── models/
│   └── [trained model checkpoints]
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The structure above is representative. Refer to the actual repository for the complete directory layout.*

---

## Scientific Considerations

MolGNN is an experimental computational research project.

Predicted molecular properties and toxicity probabilities are intended for research and educational exploration.

The predictions should not be interpreted as definitive evidence of biological safety, toxicity, or clinical suitability.

Structural similarity and model agreement provide additional context but cannot replace experimental validation.

---

## Future Improvements

- Additional molecular datasets.
- Improved molecular graph representations.
- Model calibration and uncertainty estimation.
- Expanded toxicity prediction tasks.
- Enhanced molecular visualization.
- Model interpretability and explainability.
- Larger-scale model benchmarking.

---

## Author

**Sarvani**

GitHub: [@sarvani-701](https://github.com/sarvani-701)

---

## Acknowledgements

This project builds upon publicly available molecular datasets, cheminformatics tools, and graph deep learning frameworks, including ESOL, Tox21, RDKit, PyTorch, and PyTorch Geometric.

