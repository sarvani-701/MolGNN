
import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Construction } from "lucide-react";
import ResearchResults from "./pages/ResearchResults";
import Navbar from "./components/Navbar";
import Sidebar from "./components/Sidebar";

import Dashboard from "./pages/Dashboard";
import MoleculeDesign from "./pages/MoleculeDesign";
import AnalysisHistory from "./pages/AnalysisHistory";
import About from "./pages/About";

import "./App.css";

function ComingSoon({ page }) {
  return (
    <motion.div
      className="content-page coming-soon"
      initial={{ opacity: 0, y: 15 }}
      animate={{ opacity: 1, y: 0 }}
    >
      <Construction size={38} />
      <h2>{page}</h2>
      <p>This section is planned for a future MolGNN update.</p>
    </motion.div>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");

  const renderPage = () => {
    switch (activePage) {
      case "dashboard":
        return <Dashboard />;

      case "molecule-design":
        return <MoleculeDesign />;

      case "toxicity":
        return <Dashboard />;

      case "history":
        return <AnalysisHistory />;

      case "about":
        return <About />;

      case "settings":
        return <ComingSoon page="Settings" />;

      case "research-results":
        return <ResearchResults />;  
      default:
        return <Dashboard />;
    }
  };

  return (
    <div className="app-shell">
      <Navbar />

      <div className="app-body">
        <Sidebar
          activePage={activePage}
          setActivePage={setActivePage}
        />

        <main className="main-content">
          <AnimatePresence mode="wait">
            <motion.div
              key={activePage}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.22 }}
            >
              {renderPage()}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
}
