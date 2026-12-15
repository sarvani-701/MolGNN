
import { motion } from "framer-motion";
import { Atom, Scan, Maximize2, Info } from "lucide-react";

export default function MoleculeViewer({
  smiles = "",
  structureImage = null,
  moleculeName = "Molecular Structure",
}) {
  const hasMolecule = Boolean(smiles.trim());

  return (
    <motion.section
      className="molecule-viewer-panel"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="viewer-header">
        <div>
          <div className="eyebrow">
            <Scan size={14} />
            STRUCTURE VISUALIZATION
          </div>
          <h3>{moleculeName}</h3>
        </div>

        <div className="viewer-icon">
          <Maximize2 size={17} />
        </div>
      </div>

      <div className="molecule-canvas">
        {structureImage ? (
          <img
            src={structureImage}
            alt={`2D molecular structure of ${moleculeName}`}
            className="molecule-structure-image"
          />
        ) : (
          <motion.div
            className="viewer-placeholder"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.4 }}
          >
            <div className="placeholder-atom">
              <Atom size={46} strokeWidth={1.2} />
            </div>

            <h4>
              {hasMolecule ? "Molecule Received" : "Structure Preview"}
            </h4>

            <p>
              {hasMolecule
                ? "Your SMILES input is ready. A 2D molecular structure preview will be available when visualization is connected."
                : "Enter a SMILES string to begin your molecular analysis."}
            </p>

            <div className="viewer-info">
              <Info size={14} />
              <span>2D visualization is not connected yet</span>
            </div>
          </motion.div>
        )}
      </div>

      <div className="viewer-footer">
        <span>SMILES REPRESENTATION</span>
        <code>{smiles || "Waiting for molecule input..."}</code>
      </div>
    </motion.section>
  );
}
