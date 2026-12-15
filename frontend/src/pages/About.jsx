
import { motion } from "framer-motion";
import {
  Atom,
  BrainCircuit,
  Database,
  ShieldCheck,
  GitBranch,
  FlaskConical,
} from "lucide-react";

const features = [
  {
    icon: BrainCircuit,
    title: "Graph Neural Networks",
    description:
      "GCN, GAT and GIN architectures learn molecular representations from atom and bond connectivity.",
  },
  {
    icon: Database,
    title: "Tox21 Dataset",
    description:
      "Multi-task classification across 12 biological toxicity-related assay endpoints.",
  },
  {
    icon: FlaskConical,
    title: "ESOL Regression",
    description:
      "Predicts aqueous solubility using the measured LogS values in the Delaney ESOL dataset.",
  },
  {
    icon: GitBranch,
    title: "Molecular Modifications",
    description:
      "Explores small structural changes and compares model-predicted molecular properties.",
  },
  {
    icon: ShieldCheck,
    title: "Reliability Analysis",
    description:
      "Uses structural similarity and model agreement as exploratory indicators of prediction reliability.",
  },
];

export default function About() {
  return (
    <div className="content-page">
      <motion.div
        className="page-hero"
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="eyebrow">
          <Atom size={15} />
          ABOUT THE PROJECT
        </div>

        <h1>
          The science behind <span>MolGNN</span>
        </h1>

        <p>
          A graph neural network-based platform for molecular property
          prediction, structural exploration and reliability assessment.
        </p>
      </motion.div>

      <div className="about-intro-card">
        <div className="about-intro-icon">
          <Atom size={35} />
        </div>

        <div>
          <h2>What is MolGNN?</h2>
          <p>
            MolGNN represents molecules as graphs, where atoms are nodes
            and chemical bonds are edges. Graph neural networks process
            these representations to learn patterns associated with
            molecular properties.
          </p>
        </div>
      </div>

      <div className="about-section-heading">
        <h2>Core Capabilities</h2>
        <p>The main research components of the platform.</p>
      </div>

      <div className="about-feature-grid">
        {features.map((feature, index) => {
          const Icon = feature.icon;

          return (
            <motion.article
              className="about-feature-card"
              key={feature.title}
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.07 }}
              whileHover={{ y: -4 }}
            >
              <div className="about-feature-icon">
                <Icon size={22} />
              </div>

              <h3>{feature.title}</h3>
              <p>{feature.description}</p>
            </motion.article>
          );
        })}
      </div>

      <div className="about-disclaimer">
        <ShieldCheck size={21} />

        <div>
          <strong>Research and interpretation disclaimer</strong>

          <p>
            MolGNN provides computational predictions for research and
            educational exploration. Predictions are not experimental
            measurements and must not be interpreted as proof that a
            molecule is safe, effective or suitable for use.
          </p>
        </div>
      </div>
    </div>
  );
}
