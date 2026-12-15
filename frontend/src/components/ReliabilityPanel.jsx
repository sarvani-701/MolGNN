
// import { motion } from "framer-motion";
// import { ShieldCheck, Network, Info, CheckCircle2 } from "lucide-react";

// export default function ReliabilityPanel({
//   structuralFamiliarity,
//   modelAgreement,
//   similarity,
//   predictionStd,
// }) {
//   const hasResults = [
//     structuralFamiliarity,
//     modelAgreement,
//     similarity,
//     predictionStd,
//   ].some((value) => value !== undefined && value !== null);

//   const familiarity = structuralFamiliarity || "Not calculated";
//   const agreement = modelAgreement || "Not calculated";

//   const getClass = (value) => {
//     if (value === "High") return "reliability-high";
//     if (value === "Moderate") return "reliability-medium";
//     if (value === "Low") return "reliability-low";
//     return "reliability-unknown";
//   };

//   const formatNumber = (value, digits) => {
//     if (value === undefined || value === null || !Number.isFinite(Number(value))) {
//       return "—";
//     }

//     return Number(value).toFixed(digits);
//   };

//   return (
//     <motion.section
//       className="reliability-panel"
//       initial={{ opacity: 0, y: 18 }}
//       animate={{ opacity: 1, y: 0 }}
//       transition={{ duration: 0.5 }}
//     >
//       <div className="result-heading">
//         <div>
//           <div className="eyebrow">
//             <ShieldCheck size={14} />
//             MODEL RELIABILITY
//           </div>
//           <h3>Prediction Reliability</h3>
//           <p className="tox21-subtitle">
//             Structural familiarity and model agreement indicators
//           </p>
//         </div>

//         <div className="result-icon">
//           <Network size={20} />
//         </div>
//       </div>

//       {!hasResults ? (
//         <div className="reliability-empty">
//           <Info size={20} />
//           <p>Run an analysis to view reliability indicators.</p>
//         </div>
//       ) : (
//         <div className="reliability-grid">
//           <motion.div
//             className="reliability-card"
//             whileHover={{ y: -3 }}
//           >
//             <span>Structural Familiarity</span>
//             <strong className={getClass(familiarity)}>
//               {familiarity}
//             </strong>
//             <p>Similarity to molecules in the Tox21 training set</p>
//           </motion.div>

//           <motion.div
//             className="reliability-card"
//             whileHover={{ y: -3 }}
//           >
//             <span>Model Agreement</span>
//             <strong className={getClass(agreement)}>
//               {agreement}
//             </strong>
//             <p>Prediction variation across the three Tox21 models</p>
//           </motion.div>

//           <motion.div
//             className="reliability-card"
//             whileHover={{ y: -3 }}
//           >
//             <span>Maximum Training Similarity</span>
//             <strong>{formatNumber(similarity, 3)}</strong>
//             <p>Morgan fingerprint Tanimoto similarity</p>
//           </motion.div>

//           <motion.div
//             className="reliability-card"
//             whileHover={{ y: -3 }}
//           >
//             <span>Average Prediction SD</span>
//             <strong>{formatNumber(predictionStd, 4)}</strong>
//             <p>Average variation across the three Tox21 models</p>
//           </motion.div>
//         </div>
//       )}

//       <div className="reliability-disclaimer">
//         <CheckCircle2 size={16} />
//         <span>
//           These are exploratory reliability indicators, not calibrated
//           confidence scores or guarantees of prediction accuracy.
//           Structural familiarity refers to the Tox21 training set.
//         </span>
//       </div>
//     </motion.section>
//   );
// }

import { motion } from "framer-motion";
import {
  ShieldCheck,
  Network,
  Info,
  CheckCircle2,
  BookOpen,
} from "lucide-react";

export default function ReliabilityPanel({
  structuralFamiliarity,
  modelAgreement,
  similarity,
  predictionStd,
}) {
  const hasResults = [
    structuralFamiliarity,
    modelAgreement,
    similarity,
    predictionStd,
  ].some((value) => value !== undefined && value !== null);

  const familiarity = structuralFamiliarity || "Not calculated";
  const agreement = modelAgreement || "Not calculated";

  const getClass = (value) => {
    if (value === "High") return "reliability-high";
    if (value === "Moderate") return "reliability-medium";
    if (value === "Low") return "reliability-low";
    return "reliability-unknown";
  };

  const formatNumber = (value, digits) => {
    if (
      value === undefined ||
      value === null ||
      !Number.isFinite(Number(value))
    ) {
      return "—";
    }

    return Number(value).toFixed(digits);
  };

  const formatSimilarity = (value) => {
    if (
      value === undefined ||
      value === null ||
      !Number.isFinite(Number(value))
    ) {
      return "—";
    }

    return `${(Number(value) * 100).toFixed(1)}%`;
  };

  return (
    <motion.section
      className="reliability-panel"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="result-heading">
        <div>
          <div className="eyebrow">
            <ShieldCheck size={14} />
            TOX21 MODEL RELIABILITY
          </div>

          <h3>Prediction Reliability</h3>

          <p className="tox21-subtitle">
            Structural familiarity and agreement across three trained models
          </p>
        </div>

        <div className="result-icon">
          <Network size={20} />
        </div>
      </div>

      {!hasResults ? (
        <div className="reliability-empty">
          <Info size={20} />
          <p>Run an analysis to view reliability indicators.</p>
        </div>
      ) : (
        <div className="reliability-grid">
          <motion.div
            className="reliability-card"
            whileHover={{ y: -3 }}
          >
            <span>Structural Familiarity</span>

            <strong className={getClass(familiarity)}>
              {familiarity}
            </strong>

            <p>
              Similarity to molecules in the Tox21 training set
            </p>
          </motion.div>

          <motion.div
            className="reliability-card"
            whileHover={{ y: -3 }}
          >
            <span>Model Agreement</span>

            <strong className={getClass(agreement)}>
              {agreement}
            </strong>

            <p>
              Prediction variation across the three Tox21 models
            </p>
          </motion.div>

          <motion.div
            className="reliability-card"
            whileHover={{ y: -3 }}
          >
            <span>Maximum Training Similarity</span>

            <strong>{formatSimilarity(similarity)}</strong>

            <p>
              Highest Morgan fingerprint Tanimoto similarity
            </p>
          </motion.div>

          <motion.div
            className="reliability-card"
            whileHover={{ y: -3 }}
          >
            <span>Average Prediction SD</span>

            <strong>{formatNumber(predictionStd, 4)}</strong>

            <p>
              Average standard deviation across the three models
            </p>
          </motion.div>
        </div>
      )}

      <div className="reliability-interpretation">
        <div className="eyebrow">
          <BookOpen size={14} />
          HOW TO INTERPRET RELIABILITY
        </div>

        <div className="reliability-explanation">
          <h4>1. Structural Familiarity</h4>

          <p>
            This indicator compares the molecule against the Tox21
            training molecules using Morgan fingerprints and Tanimoto
            similarity.
          </p>

          <ul>
            <li>
              <strong>High:</strong> similarity of 70% or above.
            </li>
            <li>
              <strong>Moderate:</strong> similarity from 40% to below 70%.
            </li>
            <li>
              <strong>Low:</strong> similarity below 40%.
            </li>
          </ul>
        </div>

        <div className="reliability-explanation">
          <h4>2. Model Agreement</h4>

          <p>
            Agreement is estimated from the average prediction
            standard deviation across the three trained Tox21 models.
          </p>

          <ul>
            <li>
              <strong>High:</strong> average SD of 0.05 or below.
            </li>
            <li>
              <strong>Moderate:</strong> average SD above 0.05 and up to 0.10.
            </li>
            <li>
              <strong>Low:</strong> average SD above 0.10.
            </li>
          </ul>
        </div>

        <p className="reliability-interpretation-note">
          These thresholds are exploratory. Structural familiarity
          and model agreement describe different properties. High
          agreement does not necessarily mean that a prediction is
          accurate, and high structural familiarity does not guarantee
          correct predictions.
        </p>
      </div>

      <div className="reliability-disclaimer">
        <CheckCircle2 size={16} />

        <span>
          These are exploratory reliability indicators, not calibrated
          confidence scores or guarantees of prediction accuracy.
          Structural familiarity refers specifically to the Tox21
          training dataset.
        </span>
      </div>
    </motion.section>
  );
}
