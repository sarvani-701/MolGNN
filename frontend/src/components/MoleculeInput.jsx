
import { useState } from "react";
import { motion } from "framer-motion";
import { FlaskConical, Search, RotateCcw, Sparkles } from "lucide-react";

const examples = [
  { name: "Ethanol", smiles: "CCO" },
  { name: "Aspirin", smiles: "CC(=O)OC1=CC=CC=C1C(=O)O" },
  { name: "Caffeine", smiles: "Cn1c(=O)c2c(ncn2C)n(C)c1=O" },
];

export default function MoleculeInput({
  smiles,
  setSmiles,
  onAnalyze,
  loading,
}) {
  const [inputError, setInputError] = useState("");

  const handleAnalyze = () => {
    if (!smiles.trim()) {
      setInputError("Please enter a SMILES string.");
      return;
    }

    setInputError("");
    onAnalyze();
  };

  return (
    <motion.section
      className="panel molecule-input-panel"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="panel-heading">
        <div>
          <span className="eyebrow">MOLECULAR WORKSPACE</span>
          <h3>Analyze a Molecule</h3>
          <p>Enter a molecular structure using its SMILES representation.</p>
        </div>

        <div className="panel-icon">
          <FlaskConical size={20} />
        </div>
      </div>

      <label className="input-label" htmlFor="smiles-input">
        SMILES INPUT
      </label>

      <div className="smiles-input-wrapper">
        <input
          id="smiles-input"
          type="text"
          value={smiles}
          onChange={(event) => {
            setSmiles(event.target.value);
            setInputError("");
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !loading) {
              handleAnalyze();
            }
          }}
          placeholder="Enter SMILES, e.g. CCO"
          spellCheck="false"
          autoComplete="off"
        />

        <button
          type="button"
          className="input-reset"
          onClick={() => {
            setSmiles("");
            setInputError("");
          }}
          aria-label="Clear SMILES input"
          title="Clear input"
        >
          <RotateCcw size={15} />
        </button>
      </div>

      {inputError && <p className="input-error">{inputError}</p>}

      <div className="example-section">
        <span className="input-label">TRY EXAMPLES</span>

        <div className="example-buttons">
          {examples.map((example) => (
            <button
              type="button"
              className="example-chip"
              key={example.name}
              onClick={() => {
                setSmiles(example.smiles);
                setInputError("");
              }}
            >
              {example.name}
            </button>
          ))}
        </div>
      </div>

      <motion.button
        type="button"
        className="analyze-button"
        onClick={handleAnalyze}
        disabled={loading}
        whileHover={{ scale: loading ? 1 : 1.01 }}
        whileTap={{ scale: loading ? 1 : 0.98 }}
      >
        {loading ? (
          <>
            <Sparkles size={17} className="spin-icon" />
            Analyzing Molecule...
          </>
        ) : (
          <>
            <Search size={17} />
            Run Molecular Analysis
          </>
        )}
      </motion.button>

      <div className="input-footer">
        <span>Powered by RDKit</span>
        <span>Graph Neural Network Analysis</span>
      </div>
    </motion.section>
  );
}
