
import { motion } from "framer-motion";
import {
  ShieldAlert,
  Activity,
  Info,
  BookOpen,
} from "lucide-react";

export default function Tox21Results({ assays }) {
  if (!assays || Object.keys(assays).length === 0) {
    return (
      <section className="result-panel empty-result">
        <Activity size={25} />
        <h3>Tox21 Assay Predictions</h3>
        <p>
          Run an analysis to view predictions across the 12 toxicity assays.
        </p>
      </section>
    );
  }

  const assayEntries = Object.entries(assays);

  const getActivityLabel = (probability) => {
    if (probability >= 0.7) return "Higher activity";
    if (probability >= 0.3) return "Intermediate activity";
    return "Lower activity";
  };

  const getActivityClass = (probability) => {
    if (probability >= 0.7) return "risk-high";
    if (probability >= 0.3) return "risk-medium";
    return "risk-low";
  };

  return (
    <motion.section
      className="tox21-results-panel"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="result-heading">
        <div>
          <div className="eyebrow">
            <ShieldAlert size={14} />
            TOX21 MULTI-TASK CLASSIFICATION
          </div>

          <h3>Toxicity Assay Predictions</h3>

          <p className="tox21-subtitle">
            Predicted probabilities across {assayEntries.length} biological
            assays
          </p>
        </div>

        <div className="result-icon">
          <Activity size={20} />
        </div>
      </div>

      <div className="tox21-grid">
        {assayEntries.map(([name, result], index) => {
          const probability = Number(result?.probability);

          const rawStd =
            result?.prediction_std ?? result?.model_std;

          const std =
            rawStd === null || rawStd === undefined
              ? NaN
              : Number(rawStd);

          const validProbability =
            Number.isFinite(probability) &&
            probability >= 0 &&
            probability <= 1;

          const validStd =
            Number.isFinite(std) && std >= 0;

          const percentage = validProbability
            ? probability * 100
            : 0;

          const activityClass = validProbability
            ? getActivityClass(probability)
            : "risk-medium";

          return (
            <motion.article
              className="assay-card"
              key={name}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.035 }}
            >
              <div className="assay-card-top">
                <strong>{name}</strong>

                {validProbability && (
                  <span className={`assay-status ${activityClass}`}>
                    {getActivityLabel(probability)}
                  </span>
                )}
              </div>

              <div className="assay-probability">
                {validProbability
                  ? percentage.toFixed(1)
                  : "N/A"}

                {validProbability && <span>%</span>}
              </div>

              <div
                className="assay-progress-track"
                role="img"
                aria-label={
                  validProbability
                    ? `${name}: ${percentage.toFixed(1)} percent predicted activity`
                    : `${name}: probability unavailable`
                }
              >
                <motion.div
                  className={`assay-progress-fill ${activityClass}`}
                  initial={{ width: "0%" }}
                  animate={{
                    width: `${percentage}%`,
                  }}
                  transition={{
                    duration: 0.7,
                    delay: index * 0.035,
                  }}
                />
              </div>

              <div className="assay-card-footer">
                <span>Model SD</span>
                <strong>
                  {validStd ? std.toFixed(4) : "N/A"}
                </strong>
              </div>
            </motion.article>
          );
        })}
      </div>

      <div className="tox21-interpretation">
        <div className="eyebrow">
          <BookOpen size={14} />
          HOW TO INTERPRET THESE RESULTS
        </div>

        <div className="tox21-legend">
          <div className="tox21-legend-item">
            <span className="legend-dot risk-low" />
            <div>
              <strong>Lower activity</strong>
              <p>Predicted probability below 30%.</p>
            </div>
          </div>

          <div className="tox21-legend-item">
            <span className="legend-dot risk-medium" />
            <div>
              <strong>Intermediate activity</strong>
              <p>Predicted probability from 30% to below 70%.</p>
            </div>
          </div>

          <div className="tox21-legend-item">
            <span className="legend-dot risk-high" />
            <div>
              <strong>Higher activity</strong>
              <p>Predicted probability of 70% or above.</p>
            </div>
          </div>
        </div>

        <p className="tox21-interpretation-note">
          These probability bands are exploratory display categories,
          not validated toxicity thresholds. A higher predicted assay
          probability indicates greater predicted activity in that
          particular assay; it does not establish that a molecule is
          harmful or unsafe.
        </p>

        <p className="tox21-interpretation-note">
          Model SD represents the standard deviation of predictions
          across the three trained models. Lower disagreement indicates
          greater model agreement, but does not guarantee accuracy.
        </p>
      </div>

      <div className="result-note">
        <Info size={15} />
        <span>
          Tox21 predictions are computational estimates, not experimental
          test results. They should not be used alone to determine
          chemical safety.
        </span>
      </div>
    </motion.section>
  );
}
