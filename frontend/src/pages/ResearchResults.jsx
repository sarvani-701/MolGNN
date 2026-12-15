
// import { motion } from "framer-motion";
// import {
//   BarChart3,
//   FlaskConical,
//   BrainCircuit,
//   ShieldCheck,
//   Database,
//   Info,
//   Target,
// } from "lucide-react";

// const tox21Models = [
//   { model: "GCN", roc: 0.6765, ap: 0.2101 },
//   { model: "Weighted GCN", roc: 0.6829, ap: 0.2154 },
//   { model: "GAT", roc: 0.6940, ap: 0.2281 },
//   { model: "Tuned GAT V1", roc: 0.7007, ap: 0.2239 },
//   { model: "GIN", roc: 0.6900, ap: 0.2202 },
// ];

// const esolModels = [
//   { model: "GCN", mae: 1.4898, rmse: 1.8322, r2: 0.1522 },
//   { model: "GAT", mae: 1.0273, rmse: 1.2876, r2: 0.5813 },
//   { model: "GIN", mae: 1.1049, rmse: 1.4250, r2: 0.4872 },
// ];

// const conformalGroups = [
//   { group: "Low solubility", count: 26, coverage: "76.92%" },
//   { group: "Medium solubility", count: 66, coverage: "98.48%" },
//   { group: "Higher solubility", count: 20, coverage: "90.00%" },
// ];

// function MetricCard({ icon: Icon, label, value, description }) {
//   return (
//     <div className="research-metric-card">
//       <div className="research-metric-icon">
//         <Icon size={21} />
//       </div>
//       <span>{label}</span>
//       <strong>{value}</strong>
//       <p>{description}</p>
//     </div>
//   );
// }

// function SectionHeader({ icon: Icon, eyebrow, title, description }) {
//   return (
//     <div className="research-section-header">
//       <div className="research-section-icon">
//         <Icon size={19} />
//       </div>
//       <div>
//         <span className="research-eyebrow">{eyebrow}</span>
//         <h2>{title}</h2>
//         <p>{description}</p>
//       </div>
//     </div>
//   );
// }

// export default function ResearchResults() {
//   return (
//     <div className="research-page">
//       <motion.header
//         className="research-hero"
//         initial={{ opacity: 0, y: 18 }}
//         animate={{ opacity: 1, y: 0 }}
//       >
//         <div className="research-eyebrow">
//           <BarChart3 size={15} />
//           MOLGNN RESEARCH LAB
//         </div>

//         <h1>
//           Experimental Results &
//           <br />
//           <span>Model Evaluation</span>
//         </h1>

//         <p>
//           Evaluation of graph neural networks for Tox21 toxicity
//           classification and ESOL aqueous solubility prediction.
//         </p>

//         <div className="research-hero-tags">
//           <span>Scaffold-based splits</span>
//           <span>GCN · GAT · GIN</span>
//           <span>Reliability analysis</span>
//         </div>
//       </motion.header>

//       <section className="research-overview">
//         <MetricCard
//           icon={Database}
//           label="Tox21 dataset"
//           value="8,041"
//           description="Deduplicated molecules"
//         />
//         <MetricCard
//           icon={FlaskConical}
//           label="ESOL dataset"
//           value="1,115"
//           description="Cleaned molecules"
//         />
//         <MetricCard
//           icon={BrainCircuit}
//           label="GNN architectures"
//           value="3"
//           description="GCN, GAT and GIN"
//         />
//         <MetricCard
//           icon={Target}
//           label="Tox21 assays"
//           value="12"
//           description="Multi-task classification"
//         />
//       </section>

//       <section className="research-section">
//         <SectionHeader
//           icon={BrainCircuit}
//           eyebrow="TOX21 CLASSIFICATION"
//           title="Tox21 Model Comparison"
//           description="Held-out scaffold test set performance. Higher ROC-AUC and average precision indicate better ranking performance."
//         />

//         <div className="research-table-wrap">
//           <table className="research-table">
//             <thead>
//               <tr>
//                 <th>Model</th>
//                 <th>ROC-AUC ↑</th>
//                 <th>Average Precision ↑</th>
//               </tr>
//             </thead>
//             <tbody>
//               {tox21Models.map((item) => (
//                 <tr key={item.model}>
//                   <td>{item.model}</td>
//                   <td>{item.roc.toFixed(4)}</td>
//                   <td>{item.ap.toFixed(4)}</td>
//                 </tr>
//               ))}
//             </tbody>
//           </table>
//         </div>

//         <div className="research-finding">
//           <Target size={18} />
//           <p>
//             Tuned GAT V1 achieved the highest ROC-AUC (0.7007)
//             among these configurations. Original GAT achieved the
//             highest average precision (0.2281). The two metrics
//             therefore identify different aspects of model performance.
//           </p>
//         </div>
//       </section>

//       <section className="research-section">
//         <SectionHeader
//           icon={FlaskConical}
//           eyebrow="ESOL REGRESSION"
//           title="Solubility Model Comparison"
//           description="Performance on the held-out ESOL scaffold test set. Lower MAE and RMSE and higher R² are preferable."
//         />

//         <div className="research-table-wrap">
//           <table className="research-table">
//             <thead>
//               <tr>
//                 <th>Model</th>
//                 <th>MAE ↓</th>
//                 <th>RMSE ↓</th>
//                 <th>R² ↑</th>
//               </tr>
//             </thead>
//             <tbody>
//               {esolModels.map((item) => (
//                 <tr key={item.model}>
//                   <td>{item.model}</td>
//                   <td>{item.mae.toFixed(4)}</td>
//                   <td>{item.rmse.toFixed(4)}</td>
//                   <td>{item.r2.toFixed(4)}</td>
//                 </tr>
//               ))}
//             </tbody>
//           </table>
//         </div>

//         <div className="research-finding">
//           <Target size={18} />
//           <p>
//             GAT achieved the lowest MAE (1.0273), lowest RMSE
//             (1.2876), and highest R² (0.5813) among the three
//             ESOL models on this test split.
//           </p>
//         </div>
//       </section>

//       <section className="research-section">
//         <SectionHeader
//           icon={BrainCircuit}
//           eyebrow="REPRODUCIBILITY EXPERIMENT"
//           title="Three-Seed Evaluation"
//           description="Mean and sample standard deviation across three training seeds on the same fixed scaffold split."
//         />

//         <div className="research-subsection">
//           <h3>Tox21 GAT</h3>
//           <div className="research-seed-grid">
//             <div>
//               <span>Mean ROC-AUC</span>
//               <strong>0.6795 ± 0.0126</strong>
//             </div>
//             <div>
//               <span>Mean Average Precision</span>
//               <strong>0.2164 ± 0.0084</strong>
//             </div>
//           </div>
//         </div>

//         <div className="research-subsection">
//           <h3>ESOL GAT</h3>
//           <div className="research-seed-grid">
//             <div>
//               <span>Mean MAE</span>
//               <strong>1.1184 ± 0.2112</strong>
//             </div>
//             <div>
//               <span>Mean RMSE</span>
//               <strong>1.4172 ± 0.3106</strong>
//             </div>
//             <div>
//               <span>Mean R²</span>
//               <strong>0.4765 ± 0.2364</strong>
//             </div>
//           </div>
//         </div>

//         <p className="research-caveat">
//           These results measure variability due to training seeds
//           on one fixed test split. They do not measure variability
//           across different scaffold splits or provide external validation.
//         </p>
//       </section>

//       <section className="research-section">
//         <SectionHeader
//           icon={ShieldCheck}
//           eyebrow="UNCERTAINTY EXPERIMENT"
//           title="ESOL Conformal Prediction"
//           description="An experimental prediction interval approach using the validation set for calibration."
//         />

//         <div className="research-overview conformal-overview">
//           <MetricCard
//             icon={Target}
//             label="Target coverage"
//             value="90%"
//             description="Nominal coverage level"
//           />
//           <MetricCard
//             icon={ShieldCheck}
//             label="Test coverage"
//             value="91.96%"
//             description="Observed coverage on 112 test molecules"
//           />
//           <MetricCard
//             icon={BarChart3}
//             label="Interval width"
//             value="4.9628"
//             description="Average prediction interval width"
//           />
//           <MetricCard
//             icon={FlaskConical}
//             label="Test MAE"
//             value="1.1365"
//             description="Conformal model point prediction"
//           />
//         </div>

//         <h3 className="research-table-title">
//           Coverage by solubility group
//         </h3>

//         <div className="research-table-wrap">
//           <table className="research-table">
//             <thead>
//               <tr>
//                 <th>Solubility group</th>
//                 <th>Test molecules</th>
//                 <th>Observed coverage</th>
//               </tr>
//             </thead>
//             <tbody>
//               {conformalGroups.map((item) => (
//                 <tr key={item.group}>
//                   <td>{item.group}</td>
//                   <td>{item.count}</td>
//                   <td>{item.coverage}</td>
//                 </tr>
//               ))}
//             </tbody>
//           </table>
//         </div>

//         <div className="research-warning">
//           <Info size={19} />
//           <p>
//             Overall coverage exceeded the 90% target, but the
//             low-solubility subgroup achieved only 76.92% coverage.
//             Overall coverage therefore does not guarantee equal
//             coverage across molecular subgroups.
//           </p>
//         </div>
//       </section>

//       <section className="research-section">
//         <SectionHeader
//           icon={ActivityIcon}
//           eyebrow="RELIABILITY ANALYSIS"
//           title="Prediction Reliability Findings"
//           description="Exploratory evaluation of structural familiarity and model disagreement."
//         />

//         <div className="research-finding">
//           <Info size={18} />
//           <p>
//             Across the ESOL test set, maximum training similarity
//             and prediction standard deviation were weak standalone
//             indicators of absolute prediction error. Their combined
//             linear model explained only 2.68% of the observed
//             error variance (R² = 0.0268).
//           </p>
//         </div>

//         <div className="research-finding">
//           <Info size={18} />
//           <p>
//             Bootstrap comparisons of ESOL reliability groups did
//             not establish statistically distinguishable MAE
//             differences: all six pairwise 95% confidence intervals
//             included zero.
//           </p>
//         </div>
//       </section>

//       <section className="research-section research-limitations">
//         <SectionHeader
//           icon={Info}
//           eyebrow="SCIENTIFIC INTERPRETATION"
//           title="Limitations"
//           description="Important considerations when interpreting these experiments."
//         />

//         <ul>
//           <li>
//             Results are based on scaffold-based held-out test sets;
//             external experimental validation was not performed.
//           </li>
//           <li>
//             Three-seed experiments used the same fixed test split
//             and do not establish robustness across different splits.
//           </li>
//           <li>
//             Tox21 probabilities are predictions of assay activity,
//             not definitive evidence of chemical toxicity or safety.
//           </li>
//           <li>
//             Conformal coverage was evaluated overall and by
//             subgroups; the low-solubility subgroup showed undercoverage.
//           </li>
//           <li>
//             Molecular modifications are computational candidates.
//             Predicted improvements do not demonstrate experimental
//             performance, synthetic feasibility or safety.
//           </li>
//         </ul>
//       </section>

//       <footer className="research-footer">
//         MolGNN · Graph Neural Network Molecular Analysis
//         <span>Experimental results from the current project evaluation.</span>
//       </footer>
//     </div>
//   );
// }

// function ActivityIcon({ size = 19 }) {
//   return <Activity size={size} />;
// }

import { motion } from "framer-motion";
import {
  BarChart3,
  FlaskConical,
  BrainCircuit,
  ShieldCheck,
  Database,
  Info,
  Target,
  Activity,
} from "lucide-react";

const tox21Models = [
  { model: "GCN", roc: 0.6765, ap: 0.2101 },
  { model: "Weighted GCN", roc: 0.6829, ap: 0.2154 },
  { model: "GAT", roc: 0.6940, ap: 0.2281 },
  { model: "Tuned GAT V1", roc: 0.7007, ap: 0.2239 },
  { model: "GIN", roc: 0.6900, ap: 0.2202 },
];

const esolModels = [
  { model: "GCN", mae: 1.4898, rmse: 1.8322, r2: 0.1522 },
  { model: "GAT", mae: 1.0273, rmse: 1.2876, r2: 0.5813 },
  { model: "GIN", mae: 1.1049, rmse: 1.4250, r2: 0.4872 },
];

const conformalGroups = [
  { group: "Low solubility", count: 26, coverage: "76.92%" },
  { group: "Medium solubility", count: 66, coverage: "98.48%" },
  { group: "Higher solubility", count: 20, coverage: "90.00%" },
];

function MetricCard({ icon: Icon, label, value, description }) {
  return (
    <div className="research-metric-card">
      <div className="research-metric-icon">
        <Icon size={21} />
      </div>
      <span>{label}</span>
      <strong>{value}</strong>
      <p>{description}</p>
    </div>
  );
}

function SectionHeader({ icon: Icon, eyebrow, title, description }) {
  return (
    <div className="research-section-header">
      <div className="research-section-icon">
        <Icon size={19} />
      </div>
      <div>
        <span className="research-eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
    </div>
  );
}

export default function ResearchResults() {
  return (
    <div className="research-page">
      <motion.header
        className="research-hero"
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="research-eyebrow">
          <BarChart3 size={15} />
          MOLGNN RESEARCH LAB
        </div>

        <h1>
          Experimental Results &
          <br />
          <span>Model Evaluation</span>
        </h1>

        <p>
          Evaluation of graph neural networks for Tox21 toxicity
          classification and ESOL aqueous solubility prediction.
        </p>

        <div className="research-hero-tags">
          <span>Scaffold-based splits</span>
          <span>GCN · GAT · GIN</span>
          <span>Reliability analysis</span>
        </div>
      </motion.header>

      {/* Dataset overview */}

      <section className="research-overview">
        <MetricCard
          icon={Database}
          label="Tox21 dataset"
          value="8,041"
          description="Deduplicated molecules"
        />

        <MetricCard
          icon={FlaskConical}
          label="ESOL dataset"
          value="1,115"
          description="Cleaned molecules"
        />

        <MetricCard
          icon={BrainCircuit}
          label="GNN architectures"
          value="3"
          description="GCN, GAT and GIN"
        />

        <MetricCard
          icon={Target}
          label="Tox21 assays"
          value="12"
          description="Multi-task classification"
        />
      </section>

      {/* Tox21 comparison */}

      <section className="research-section">
        <SectionHeader
          icon={BrainCircuit}
          eyebrow="TOX21 CLASSIFICATION"
          title="Tox21 Model Comparison"
          description="Held-out scaffold test set performance. Higher ROC-AUC and average precision indicate better ranking performance."
        />

        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>ROC-AUC ↑</th>
                <th>Average Precision ↑</th>
              </tr>
            </thead>

            <tbody>
              {tox21Models.map((item) => (
                <tr key={item.model}>
                  <td>{item.model}</td>
                  <td>{item.roc.toFixed(4)}</td>
                  <td>{item.ap.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-finding">
          <Target size={18} />
          <p>
            Tuned GAT V1 achieved the highest ROC-AUC (0.7007)
            among these configurations. Original GAT achieved the
            highest average precision (0.2281). The two metrics
            therefore identify different aspects of model performance.
          </p>
        </div>
      </section>

      {/* ESOL comparison */}

      <section className="research-section">
        <SectionHeader
          icon={FlaskConical}
          eyebrow="ESOL REGRESSION"
          title="Solubility Model Comparison"
          description="Performance on the held-out ESOL scaffold test set. Lower MAE and RMSE and higher R² are preferable."
        />

        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>MAE ↓</th>
                <th>RMSE ↓</th>
                <th>R² ↑</th>
              </tr>
            </thead>

            <tbody>
              {esolModels.map((item) => (
                <tr key={item.model}>
                  <td>{item.model}</td>
                  <td>{item.mae.toFixed(4)}</td>
                  <td>{item.rmse.toFixed(4)}</td>
                  <td>{item.r2.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-finding">
          <Target size={18} />
          <p>
            GAT achieved the lowest MAE (1.0273), lowest RMSE
            (1.2876), and highest R² (0.5813) among the three
            ESOL models on this test split.
          </p>
        </div>
      </section>

      {/* Three-seed evaluation */}

      <section className="research-section">
        <SectionHeader
          icon={BrainCircuit}
          eyebrow="REPRODUCIBILITY EXPERIMENT"
          title="Three-Seed Evaluation"
          description="Mean and sample standard deviation across three training seeds on the same fixed scaffold split."
        />

        <div className="research-subsection">
          <h3>Tox21 GAT</h3>

          <div className="research-seed-grid">
            <div>
              <span>Mean ROC-AUC</span>
              <strong>0.6795 ± 0.0126</strong>
            </div>

            <div>
              <span>Mean Average Precision</span>
              <strong>0.2164 ± 0.0084</strong>
            </div>
          </div>
        </div>

        <div className="research-subsection">
          <h3>ESOL GAT</h3>

          <div className="research-seed-grid">
            <div>
              <span>Mean MAE</span>
              <strong>1.1184 ± 0.2112</strong>
            </div>

            <div>
              <span>Mean RMSE</span>
              <strong>1.4172 ± 0.3106</strong>
            </div>

            <div>
              <span>Mean R²</span>
              <strong>0.4765 ± 0.2364</strong>
            </div>
          </div>
        </div>

        <p className="research-caveat">
          These results measure variability due to training seeds
          on one fixed test split. They do not measure variability
          across different scaffold splits or provide external validation.
        </p>
      </section>

      {/* Conformal prediction */}

      <section className="research-section">
        <SectionHeader
          icon={ShieldCheck}
          eyebrow="UNCERTAINTY EXPERIMENT"
          title="ESOL Conformal Prediction"
          description="An experimental prediction interval approach using the validation set for calibration."
        />

        <div className="research-overview conformal-overview">
          <MetricCard
            icon={Target}
            label="Target coverage"
            value="90%"
            description="Nominal coverage level"
          />

          <MetricCard
            icon={ShieldCheck}
            label="Test coverage"
            value="91.96%"
            description="Observed coverage on 112 test molecules"
          />

          <MetricCard
            icon={BarChart3}
            label="Interval width"
            value="4.9628"
            description="Average prediction interval width"
          />

          <MetricCard
            icon={FlaskConical}
            label="Test MAE"
            value="1.1365"
            description="Conformal model point prediction"
          />
        </div>

        <h3 className="research-table-title">
          Coverage by solubility group
        </h3>

        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Solubility group</th>
                <th>Test molecules</th>
                <th>Observed coverage</th>
              </tr>
            </thead>

            <tbody>
              {conformalGroups.map((item) => (
                <tr key={item.group}>
                  <td>{item.group}</td>
                  <td>{item.count}</td>
                  <td>{item.coverage}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-warning">
          <Info size={19} />
          <p>
            Overall coverage exceeded the 90% target, but the
            low-solubility subgroup achieved only 76.92% coverage.
            Overall coverage therefore does not guarantee equal
            coverage across molecular subgroups.
          </p>
        </div>
      </section>

      {/* Reliability findings */}

      <section className="research-section">
        <SectionHeader
          icon={Activity}
          eyebrow="RELIABILITY ANALYSIS"
          title="Prediction Reliability Findings"
          description="Exploratory evaluation of structural familiarity and model disagreement."
        />

        <div className="research-finding">
          <Info size={18} />
          <p>
            Across the ESOL test set, maximum training similarity
            and prediction standard deviation were weak standalone
            indicators of absolute prediction error. Their combined
            linear model explained only 2.68% of the observed
            error variance (R² = 0.0268).
          </p>
        </div>

        <div className="research-finding">
          <Info size={18} />
          <p>
            Bootstrap comparisons of ESOL reliability groups did
            not establish statistically distinguishable MAE
            differences: all six pairwise 95% confidence intervals
            included zero.
          </p>
        </div>
      </section>

      {/* Limitations */}

      <section className="research-section research-limitations">
        <SectionHeader
          icon={Info}
          eyebrow="SCIENTIFIC INTERPRETATION"
          title="Limitations"
          description="Important considerations when interpreting these experiments."
        />

        <ul>
          <li>
            Results are based on scaffold-based held-out test sets;
            external experimental validation was not performed.
          </li>

          <li>
            Three-seed experiments used the same fixed test split
            and do not establish robustness across different splits.
          </li>

          <li>
            Tox21 probabilities are predictions of assay activity,
            not definitive evidence of chemical toxicity or safety.
          </li>

          <li>
            Conformal coverage was evaluated overall and by
            subgroups; the low-solubility subgroup showed undercoverage.
          </li>

          <li>
            Molecular modifications are computational candidates.
            Predicted improvements do not demonstrate experimental
            performance, synthetic feasibility or safety.
          </li>
        </ul>
      </section>

      <footer className="research-footer">
        MolGNN · Graph Neural Network Molecular Analysis

        <span>
          Experimental results from the current project evaluation.
        </span>
      </footer>
    </div>
  );
}
