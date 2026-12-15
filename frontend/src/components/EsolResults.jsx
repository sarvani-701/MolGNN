
import { motion } from "framer-motion";
import {
  Droplets,
  TrendingUp,
  Info,
  Fingerprint,
  ShieldCheck,
  BookOpen,
} from "lucide-react";

export default function EsolResults({
  prediction,
  structuralFamiliarity,
  similarity,
}) {
  if (prediction === null || prediction === undefined) {
    return (
      <section className="result-panel empty-result">
        <Droplets size={25} />
        <h3>Solubility Prediction</h3>
        <p>
          Run a molecular analysis to see the predicted aqueous solubility.
        </p>
      </section>
    );
  }

  const value = Number(prediction);

  if (!Number.isFinite(value)) {
    return (
      <section className="result-panel empty-result">
        <Droplets size={25} />
        <h3>Solubility Prediction</h3>
        <p>The model returned an invalid prediction. Please try again.</p>
      </section>
    );
  }

  let category = "Moderate solubility";
  let description =
    "The model predicts intermediate aqueous solubility.";

  if (value >= 0) {
    category = "Higher predicted solubility";
    description =
      "The model predicts relatively higher aqueous solubility.";
  } else if (value <= -5) {
    category = "Lower predicted solubility";
    description =
      "The model predicts relatively low aqueous solubility.";
  }

  const scalePosition = Math.max(
    0,
    Math.min(100, ((value + 10) / 12) * 100)
  );

  const similarityValue = Number(similarity);
  const hasSimilarity =
    similarity !== null &&
    similarity !== undefined &&
    Number.isFinite(similarityValue);

  const familiarity = structuralFamiliarity || "Unavailable";

  const familiarityDescription = {
    High: "The molecule has relatively high structural similarity to at least one molecule in the ESOL training dataset.",
    Moderate:
      "The molecule has moderate structural similarity to the ESOL training dataset.",
    Low: "The molecule has relatively low structural similarity to molecules in the ESOL training dataset.",
  };

  const familiarityExplanation =
    familiarityDescription[familiarity] ||
    "Structural familiarity could not be determined for this molecule.";

  return (
    <motion.section
      className="result-panel esol-result"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45 }}
    >
      <div className="result-heading">
        <div>
          <div className="eyebrow">
            <Droplets size={14} />
            ESOL REGRESSION
          </div>
          <h3>Aqueous Solubility</h3>
        </div>

        <div className="result-icon">
          <TrendingUp size={20} />
        </div>
      </div>

      <div className="esol-value">
        <span>{value.toFixed(3)}</span>
        <small>LogS</small>
      </div>

      <div className="esol-category">
        <span className="category-dot" />
        {category}
      </div>

      <p className="result-description">{description}</p>

      <div className="esol-scale">
        <div className="scale-labels">
          <span>Lower</span>
          <span>Higher</span>
        </div>

        <div
          className="scale-track"
          role="img"
          aria-label={`Illustrative LogS scale. Prediction position: ${scalePosition.toFixed(1)} percent.`}
        >
          <motion.div
            className="scale-indicator"
            initial={{ left: "0%" }}
            animate={{ left: `${scalePosition}%` }}
            transition={{ duration: 0.7, ease: "easeOut" }}
          />
        </div>

        <div className="scale-caption">
          Illustrative LogS scale
        </div>
      </div>

      <div className="esol-reliability">
        <div className="result-heading">
          <div>
            <div className="eyebrow">
              <Fingerprint size={14} />
              ESOL MODEL RELIABILITY
            </div>
            <h3>Structural Familiarity</h3>
          </div>

          <div className="result-icon">
            <ShieldCheck size={20} />
          </div>
        </div>

        <div className="reliability-indicators">
          <div className="reliability-item">
            <span className="reliability-label">
              Training familiarity
            </span>
            <strong>{familiarity}</strong>
          </div>

          <div className="reliability-item">
            <span className="reliability-label">
              Maximum training similarity
            </span>
            <strong>
              {hasSimilarity
                ? `${(similarityValue * 100).toFixed(1)}%`
                : "Unavailable"}
            </strong>
          </div>
        </div>

        <p className="reliability-description">
          {familiarityExplanation}
        </p>

        <p className="reliability-description">
          Similarity is calculated using molecular fingerprints and
          Tanimoto similarity against the ESOL training molecules.
          Greater similarity indicates structural familiarity, but
          does not guarantee prediction accuracy.
        </p>
      </div>

      <div className="esol-interpretation">
        <div className="eyebrow">
          <BookOpen size={14} />
          HOW TO INTERPRET THIS RESULT
        </div>

        <ul>
          <li>
            Higher LogS values indicate greater predicted aqueous
            solubility.
          </li>
          <li>
            Higher structural similarity indicates that the model
            has encountered more structurally similar molecules
            during training.
          </li>
          <li>
            Structural familiarity is not a calibrated measure of
            prediction accuracy.
          </li>
        </ul>
      </div>

      <div className="result-note">
        <Info size={15} />
        <span>
          This is a model prediction, not an experimental measurement.
          It should not be treated as proof of actual solubility.
        </span>
      </div>
    </motion.section>
  );
}
