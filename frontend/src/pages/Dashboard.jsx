
import { useState } from "react";
import { motion } from "framer-motion";
import { Activity, FlaskConical, Dna, Sparkles } from "lucide-react";

import MoleculeInput from "../components/MoleculeInput";
import MoleculeViewer from "../components/MoleculeViewer";
import EsolResults from "../components/EsolResults";
import Tox21Results from "../components/Tox21Results";
import ReliabilityPanel from "../components/ReliabilityPanel";
import LoadingAnimation from "../components/LoadingAnimation";

import {
  predictSolubility,
  predictToxicity,
  validateMolecule,
  visualizeMolecule,
} from "../services/api";

import { saveAnalysisHistory } from "../services/analysisHistory";

export default function Dashboard() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [smiles, setSmiles] = useState("");
  const [moleculeInfo, setMoleculeInfo] = useState(null);
  const [structureImage, setStructureImage] = useState(null);
  const [esol, setEsol] = useState(null);
  const [esolReliability, setEsolReliability] = useState(null);
  const [tox21, setTox21] = useState(null);

  const handleAnalyze = async (inputSmiles) => {
    if (!inputSmiles.trim()) {
      setError("Please enter a SMILES string.");
      return;
    }

    setLoading(true);
    setError("");

    setSmiles(inputSmiles);
    setMoleculeInfo(null);
    setStructureImage(null);
    setEsol(null);
    setEsolReliability(null);
    setTox21(null);

    try {
      const validation = await validateMolecule(inputSmiles);
      setMoleculeInfo(validation);

      const [solubility, toxicity, visualization] = await Promise.all([
        predictSolubility(validation.smiles),
        predictToxicity(validation.smiles),
        visualizeMolecule(validation.smiles),
      ]);

      setEsol(solubility.predicted_logS);
      setEsolReliability(solubility.reliability);
      setTox21(toxicity);
      setStructureImage(visualization.structure_image);

      // Save only after validation and all three requests succeed.
      saveAnalysisHistory({
        smiles: validation.smiles,
        predictedLogS: solubility.predicted_logS,
        assayCount: Object.keys(toxicity.assays || {}).length,
      });
    } catch (err) {
      console.error("Molecular analysis failed:", err);
      setError(err.message || "Molecular analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const hasResults = esol !== null && tox21 !== null;

  return (
    <div className="dashboard-page">
      {loading && <LoadingAnimation />}

      <motion.section
        className="dashboard-hero"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="hero-content">
          <div className="hero-eyebrow">
            <Sparkles size={15} />
            INTELLIGENT MOLECULAR DISCOVERY
          </div>

          <h1>
            Understand molecules.
            <br />
            <span>Predict their properties.</span>
          </h1>

          <p>
            Explore molecular solubility and toxicity predictions powered
            by graph neural networks.
          </p>

          <div className="hero-stat-row">
            <div className="hero-stat">
              <FlaskConical size={17} />
              <span>ESOL Regression</span>
            </div>

            <div className="hero-stat">
              <Dna size={17} />
              <span>12 Tox21 Assays</span>
            </div>

            <div className="hero-stat">
              <Activity size={17} />
              <span>GNN Models</span>
            </div>
          </div>
        </div>

        <div className="hero-decoration">
          <div className="hero-orbit orbit-one" />
          <div className="hero-orbit orbit-two" />
          <div className="hero-orbit orbit-three" />
          <div className="hero-core">
            <Dna size={58} strokeWidth={1.1} />
          </div>
        </div>
      </motion.section>

      <div className="dashboard-main-grid">
        <MoleculeInput
          smiles={smiles}
          setSmiles={setSmiles}
          onAnalyze={() => handleAnalyze(smiles)}
          loading={loading}
        />

        <MoleculeViewer
          smiles={moleculeInfo?.smiles || smiles}
          structureImage={structureImage}
          moleculeName={
            moleculeInfo
              ? `${moleculeInfo.num_atoms} atoms detected`
              : "Molecular Structure"
          }
        />
      </div>

      {error && (
        <div className="dashboard-error" role="alert">
          {error}
        </div>
      )}

      {hasResults && (
        <motion.section
          className="analysis-results"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="section-heading">
            <div>
              <div className="eyebrow">ANALYSIS OUTPUT</div>
              <h2>Prediction Results</h2>
              <p>
                Results for <code>{moleculeInfo?.smiles || smiles}</code>
              </p>
            </div>

            <span className="results-ready">ANALYSIS COMPLETE</span>
          </div>

          <div className="results-top-grid">
            <EsolResults
              prediction={esol}
              structuralFamiliarity={
                esolReliability?.structural_familiarity
              }
              similarity={
                esolReliability?.max_training_similarity
              }
            />

            <ReliabilityPanel
              modelAgreement={
                tox21?.reliability?.model_agreement
              }
              structuralFamiliarity={
                tox21?.reliability?.structural_familiarity
              }
              similarity={
                tox21?.reliability?.max_training_similarity
              }
              predictionStd={
                tox21?.reliability?.average_prediction_std
              }
            />
          </div>

          <Tox21Results assays={tox21.assays} />
        </motion.section>
      )}

      {!hasResults && !loading && !error && (
        <div className="dashboard-empty-state">
          <div className="empty-state-icon">
            <Activity size={24} />
          </div>

          <h3>Your molecular analysis starts here</h3>

          <p>
            Enter a SMILES string above to generate solubility and
            12-assay toxicity predictions.
          </p>
        </div>
      )}
    </div>
  );
}
