
import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  FlaskConical,
  WandSparkles,
  GitBranch,
  ArrowRight,
  Info,
  LoaderCircle,
  ChevronDown,
  TrendingUp,
  Fingerprint,
  ShieldCheck,
  ArrowUpDown,
  CheckSquare,
  Square,
  X,
  Trophy,
} from "lucide-react";

import { modifyMolecule } from "../services/api";

export default function MoleculeDesign() {
  const [smiles, setSmiles] = useState("");
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sortBy, setSortBy] = useState("highest");
  const [selectedCandidates, setSelectedCandidates] = useState([]);

  const handleGenerate = async () => {
    if (!smiles.trim()) {
      setError("Please enter a SMILES string first.");
      return;
    }

    setLoading(true);
    setError("");
    setResults(null);
    setSelectedCandidates([]);

    try {
      const data = await modifyMolecule(smiles.trim());
      setResults(data);
    } catch (err) {
      setError(err.message || "Molecular modification failed.");
    } finally {
      setLoading(false);
    }
  };

  const formatNumber = (value, digits = 3) => {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "N/A";
  };

  const formatChange = (value) => {
  const number = Number(value);

  if (!Number.isFinite(number)) return "N/A";

  // Prevent tiny values from displaying as -0.000
  const rounded = Number(number.toFixed(3));

  if (rounded === 0) return "0.000";

  return `${rounded > 0 ? "+" : ""}${rounded.toFixed(3)}`;
};

  const sortedCandidates = useMemo(() => {
    if (!results?.candidates) return [];

    return [...results.candidates].sort((a, b) => {
      const aValue = Number(a.predicted_logS);
      const bValue = Number(b.predicted_logS);

      if (sortBy === "lowest") return aValue - bValue;
      if (sortBy === "change") {
        return Number(b.logS_change) - Number(a.logS_change);
      }

      return bValue - aValue;
    });
  }, [results, sortBy]);

  const toggleCandidate = (candidateSmiles) => {
    setSelectedCandidates((current) => {
      if (current.includes(candidateSmiles)) {
        return current.filter((item) => item !== candidateSmiles);
      }

      if (current.length >= 3) {
        return current;
      }

      return [...current, candidateSmiles];
    });
  };

  const comparisonCandidates = sortedCandidates.filter((candidate) =>
    selectedCandidates.includes(candidate.smiles)
  );

  const getBestCandidate = () => {
    if (!sortedCandidates.length) return null;

    return [...sortedCandidates].sort(
      (a, b) =>
        Number(b.predicted_logS) - Number(a.predicted_logS)
    )[0];
  };

  return (
    <div className="content-page molecule-design-page">
      <motion.div
        className="page-hero"
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="eyebrow">
          <WandSparkles size={15} />
          MOLECULAR EXPLORATION
        </div>

        <h1>
          Molecule <span>Design Studio</span>
        </h1>

        <p>
          Generate structural alternatives and explore their predicted
          solubility, toxicity assay probabilities, and reliability.
        </p>
      </motion.div>

      <div className="design-feature-grid">
        <motion.div className="design-feature-card" whileHover={{ y: -5 }}>
          <div className="design-feature-icon">
            <FlaskConical size={24} />
          </div>

          <h3>Structural Modifications</h3>

          <p>
            Generate alternative molecular structures using RDKit
            substitutions and functional group changes.
          </p>

          <span className="feature-status">
            RDKit pipeline connected
          </span>
        </motion.div>

        <motion.div className="design-feature-card" whileHover={{ y: -5 }}>
          <div className="design-feature-icon violet">
            <GitBranch size={24} />
          </div>

          <h3>Property Comparison</h3>

          <p>
            Compare ESOL predictions, all 12 Tox21 assays, and
            structural reliability indicators.
          </p>

          <span className="feature-status">
            GNN prediction pipeline connected
          </span>
        </motion.div>
      </div>

      <section className="design-workspace">
        <div className="workspace-header">
          <div>
            <div className="eyebrow">
              <WandSparkles size={14} />
              INTERACTIVE WORKSPACE
            </div>

            <h2>Generate Molecular Alternatives</h2>

            <p>
              Enter a valid SMILES string to generate and evaluate
              modified molecular structures.
            </p>
          </div>
        </div>

        <div className="design-input-group">
          <label htmlFor="design-smiles">
            Original molecule SMILES
          </label>

          <div className="design-input-row">
            <input
              id="design-smiles"
              type="text"
              value={smiles}
              onChange={(event) => setSmiles(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !loading) {
                  handleGenerate();
                }
              }}
              placeholder="Example: CCO"
              disabled={loading}
            />

            <button
              type="button"
              className="design-generate-button"
              onClick={handleGenerate}
              disabled={loading || !smiles.trim()}
            >
              {loading ? (
                <>
                  <LoaderCircle className="loading-spinner" size={18} />
                  Generating...
                </>
              ) : (
                <>
                  <WandSparkles size={18} />
                  Generate
                </>
              )}
            </button>
          </div>

          <div className="design-example-row">
            <span>Try an example:</span>

            {[
              { label: "Ethanol", value: "CCO" },
              { label: "Aspirin", value: "CC(=O)Oc1ccccc1C(=O)O" },
              {
                label: "Caffeine",
                value: "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
              },
            ].map((example) => (
              <button
                key={example.label}
                type="button"
                onClick={() => setSmiles(example.value)}
                disabled={loading}
              >
                {example.label}
              </button>
            ))}
          </div>
        </div>

        {error && (
          <div className="dashboard-error" role="alert">
            {error}
          </div>
        )}

        {loading && (
          <div className="design-loading">
            <LoaderCircle className="loading-spinner" size={25} />
            <div>
              <strong>Evaluating molecular alternatives</strong>
              <p>
                Running RDKit modifications and GNN predictions.
                This may take a few moments.
              </p>
            </div>
          </div>
        )}

        {results && (
          <motion.div
            className="design-results"
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <div className="design-results-heading">
              <div>
                <div className="eyebrow">GENERATION COMPLETE</div>
                <h2>Candidate Molecules</h2>
                <p>
                  Original molecule:{" "}
                  <code>{results.original_smiles}</code>
                </p>
              </div>

              <div className="candidate-count">
                <strong>{results.candidate_count}</strong>
                <span>candidates</span>
              </div>
            </div>

            <div className="original-molecule-summary">
              <div>
                <span>Original predicted LogS</span>
                <strong>
                  {formatNumber(results.original_predicted_logS)}
                </strong>
              </div>

              <div>
                <span>Original SMILES</span>
                <code>{results.original_smiles}</code>
              </div>
            </div>

            {sortedCandidates.length === 0 ? (
              <div className="design-empty-results">
                <Info size={22} />
                <p>
                  No valid alternative structures were generated
                  for this molecule.
                </p>
              </div>
            ) : (
              <>
                <div className="candidate-tools">
                  <div>
                    <div className="eyebrow">
                      <ArrowUpDown size={14} />
                      CANDIDATE RANKING
                    </div>
                    <p>Arrange candidates by predicted properties.</p>
                  </div>

                  <select
                    value={sortBy}
                    onChange={(event) => setSortBy(event.target.value)}
                    aria-label="Sort candidates"
                  >
                    <option value="highest">Highest LogS first</option>
                    <option value="lowest">Lowest LogS first</option>
                    <option value="change">Largest LogS improvement</option>
                  </select>
                </div>

                <div className="candidate-grid">
                  {sortedCandidates.map((candidate, index) => {
                    const isSelected = selectedCandidates.includes(
                      candidate.smiles
                    );

                    const bestCandidate =
                      candidate.smiles === getBestCandidate()?.smiles;

                    return (
                      <motion.article
                        className={`candidate-card ${isSelected ? "candidate-selected" : ""}`}
                        key={candidate.smiles}
                        initial={{ opacity: 0, y: 12 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: index * 0.06 }}
                      >
                        <div className="candidate-card-header">
                          <span className="candidate-number">
                            RANK {index + 1} · CANDIDATE {index + 1}
                          </span>

                          <span className="candidate-status">
                            RDKit valid
                          </span>
                        </div>

                        {bestCandidate && (
                          <div className="candidate-best-label">
                            <Trophy size={13} />
                            Highest predicted LogS
                          </div>
                        )}

                        <code className="candidate-smiles">
                          {candidate.smiles}
                        </code>

                        <div className="candidate-property-grid">
                          <div className="candidate-property">
                            <span>Predicted LogS</span>
                            <strong>
                              {formatNumber(candidate.predicted_logS)}
                            </strong>
                          </div>

                          <div className="candidate-property">
                            <span>LogS change</span>
                            <strong
                              className={
                                candidate.logS_change >= 0
                                  ? "positive-value"
                                  : "negative-value"
                              }
                            >
                              {formatChange(candidate.logS_change)}
                            </strong>
                          </div>
                        </div>

                        <div className="candidate-reliability">
                          <div className="candidate-reliability-title">
                            <Fingerprint size={15} />
                            ESOL structural familiarity
                          </div>

                          <div className="candidate-reliability-values">
                            <strong>
                              {candidate.esol_reliability
                                ?.structural_familiarity || "N/A"}
                            </strong>

                            <span>
                              {formatNumber(
                                Number(
                                  candidate.esol_reliability
                                    ?.max_training_similarity
                                ) * 100,
                                1
                              )}% similarity
                            </span>
                          </div>

                          <div className="candidate-reliability-title">
                            <ShieldCheck size={15} />
                            Tox21 model agreement
                          </div>

                          <div className="candidate-reliability-values">
                            <strong>
                              {candidate.tox21_reliability
                                ?.model_agreement || "N/A"}
                            </strong>

                            <span>
                              {candidate.tox21_reliability
                                ?.structural_familiarity || "N/A"} familiarity
                            </span>
                          </div>
                        </div>

                        <div className="candidate-toxicity">
                          <details>
                            <summary>
                              <span>
                                <TrendingUp size={15} />
                                View 12 Tox21 assay comparisons
                              </span>
                              <ChevronDown size={17} />
                            </summary>

                            <div className="assay-comparison-list">
                              {Object.entries(candidate.assays || {}).map(
                                ([assay, values]) => (
                                  <div
                                    className="assay-comparison-row"
                                    key={assay}
                                  >
                                    <strong>{assay}</strong>

                                    <span>
                                      Original:{" "}
                                      {formatNumber(
                                        values.original_probability,
                                        3
                                      )}
                                    </span>

                                    <span>
                                      Modified:{" "}
                                      {formatNumber(
                                        values.modified_probability,
                                        3
                                      )}
                                    </span>

                                    <span
                                      className={
                                        values.change >= 0
                                          ? "negative-value"
                                          : "positive-value"
                                      }
                                    >
                                      Change: {formatChange(values.change)}
                                    </span>
                                  </div>
                                )
                              )}
                            </div>
                          </details>
                        </div>

                        <button
                          type="button"
                          className="candidate-select-button"
                          onClick={() => toggleCandidate(candidate.smiles)}
                          disabled={!isSelected && selectedCandidates.length >= 3}
                        >
                          {isSelected ? (
                            <>
                              <CheckSquare size={16} />
                              Selected for comparison
                            </>
                          ) : (
                            <>
                              <Square size={16} />
                              Select to compare
                            </>
                          )}
                        </button>
                      </motion.article>
                    );
                  })}
                </div>

                {selectedCandidates.length > 0 && (
                  <section className="candidate-comparison">
                    <div className="comparison-heading">
                      <div>
                        <div className="eyebrow">
                          <GitBranch size={14} />
                          SIDE-BY-SIDE ANALYSIS
                        </div>

                        <h2>Candidate Comparison</h2>

                        <p>
                          Comparing {selectedCandidates.length} of 3
                          available selection slots.
                        </p>
                      </div>

                      <button
                        type="button"
                        className="comparison-clear-button"
                        onClick={() => setSelectedCandidates([])}
                      >
                        <X size={15} />
                        Clear selection
                      </button>
                    </div>

                    <div className="comparison-table-wrap">
                      <table className="comparison-table">
                        <thead>
                          <tr>
                            <th>Property</th>
                            {comparisonCandidates.map((candidate) => (
                              <th key={candidate.smiles}>
                                {candidate.smiles}
                              </th>
                            ))}
                          </tr>
                        </thead>

                        <tbody>
                          <tr>
                            <td>Predicted LogS</td>
                            {comparisonCandidates.map((candidate) => (
                              <td key={candidate.smiles}>
                                {formatNumber(candidate.predicted_logS)}
                              </td>
                            ))}
                          </tr>

                          <tr>
                            <td>LogS change</td>
                            {comparisonCandidates.map((candidate) => (
                              <td key={candidate.smiles}>
                                {formatChange(candidate.logS_change)}
                              </td>
                            ))}
                          </tr>

                          <tr>
                            <td>ESOL familiarity</td>
                            {comparisonCandidates.map((candidate) => (
                              <td key={candidate.smiles}>
                                {candidate.esol_reliability
                                  ?.structural_familiarity || "N/A"}
                              </td>
                            ))}
                          </tr>

                          <tr>
                            <td>ESOL similarity</td>
                            {comparisonCandidates.map((candidate) => (
                              <td key={candidate.smiles}>
                                {formatNumber(
                                  Number(
                                    candidate.esol_reliability
                                      ?.max_training_similarity
                                  ) * 100,
                                  1
                                )}%
                              </td>
                            ))}
                          </tr>

                          <tr>
                            <td>Tox21 model agreement</td>
                            {comparisonCandidates.map((candidate) => (
                              <td key={candidate.smiles}>
                                {candidate.tox21_reliability
                                  ?.model_agreement || "N/A"}
                              </td>
                            ))}
                          </tr>

                          {Object.keys(
                            comparisonCandidates[0]?.assays || {}
                          ).map((assay) => (
                            <tr key={assay}>
                              <td>{assay} probability change</td>

                              {comparisonCandidates.map((candidate) => (
                                <td key={candidate.smiles}>
                                  {formatChange(
                                    candidate.assays?.[assay]?.change
                                  )}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <p className="comparison-disclaimer">
                      Tox21 probability changes are model estimates.
                      A positive or negative change is not, by itself,
                      evidence of a biological effect or improved safety.
                    </p>
                  </section>
                )}
              </>
            )}

            <div className="workspace-note">
              <Info size={16} />
              <span>{results.disclaimer}</span>
            </div>
          </motion.div>
        )}
      </section>

      <div className="design-flow">
        <span>Original Molecule</span>
        <ArrowRight size={17} />
        <span>RDKit Modifications</span>
        <ArrowRight size={17} />
        <span>GNN Evaluation</span>
        <ArrowRight size={17} />
        <span>Reliability Analysis</span>
      </div>
    </div>
  );
}
