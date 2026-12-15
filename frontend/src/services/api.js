
const API_BASE_URL = "http://127.0.0.1:8000";

async function postRequest(endpoint, smiles) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ smiles }),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Something went wrong.");
  }

  return data;
}

export async function predictSolubility(smiles) {
  return postRequest("/predict/esol", smiles);
}

export async function predictToxicity(smiles) {
  return postRequest("/predict/tox21", smiles);
}

export async function validateMolecule(smiles) {
  return postRequest("/validate", smiles);
}

export async function visualizeMolecule(smiles) {
  return postRequest("/visualize", smiles);
}
export async function modifyMolecule(smiles) {
  return postRequest("/modify", smiles);
}