
import { motion } from "framer-motion";
import { Atom, Activity } from "lucide-react";

export default function LoadingAnimation() {
  return (
    <motion.div
      className="loading-overlay"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
    >
      <div className="loading-content">
        <motion.div
          className="loading-atom"
          animate={{ rotate: 360 }}
          transition={{
            duration: 5,
            repeat: Infinity,
            ease: "linear",
          }}
        >
          <Atom size={54} strokeWidth={1.2} />
        </motion.div>

        <motion.div
          className="loading-pulse"
          animate={{ scale: [1, 1.25, 1], opacity: [0.4, 1, 0.4] }}
          transition={{ duration: 1.5, repeat: Infinity }}
        >
          <Activity size={20} />
        </motion.div>

        <h3>Analyzing Molecule</h3>

        <p>
          Processing molecular graphs and running neural network predictions...
        </p>

        <div className="loading-progress">
          <motion.div
            animate={{ x: ["-100%", "200%"] }}
            transition={{
              duration: 1.5,
              repeat: Infinity,
              ease: "easeInOut",
            }}
          />
        </div>

        <span>GCN · GAT · GIN</span>
      </div>
    </motion.div>
  );
}
