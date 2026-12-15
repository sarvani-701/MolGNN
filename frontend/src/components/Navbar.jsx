
import { motion } from "framer-motion";
import { Atom, Activity } from "lucide-react";

export default function Navbar() {
  return (
    <motion.header
      className="navbar"
      initial={{ y: -25, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.5 }}
    >
      <div className="navbar-brand">
        <div className="brand-icon">
          <Atom size={25} />
        </div>

        <div>
          <h2>MolGNN</h2>
          <span>MOLECULAR INTELLIGENCE</span>
        </div>
      </div>

      <div className="navbar-status">
        <span className="status-dot" />
        <span>AI ENGINE ONLINE</span>
      </div>

      <div className="navbar-actions">
        <div className="navbar-model">
          <Activity size={15} />
          <span>GCN · GAT · GIN</span>
        </div>
      </div>
    </motion.header>
  );
}
