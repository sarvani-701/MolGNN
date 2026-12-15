
import { motion } from "framer-motion";
import {
  LayoutDashboard,
  FlaskConical,
  Dna,
  History,
  Info,
  Settings,
  ChevronRight,
  BarChart3,
} from "lucide-react";

const menuItems = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "molecule-design", label: "Molecule Design", icon: FlaskConical },
  { id: "toxicity", label: "Toxicity Analysis", icon: Dna },
  { id: "history", label: "Analysis History", icon: History },
  { id: "research-results", label: "Research Results", icon: BarChart3 },
];

export default function Sidebar({ activePage, setActivePage }) {
  return (
    <motion.aside
      className="sidebar"
      initial={{ x: -25, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ duration: 0.45 }}
    >
      <div className="sidebar-section-label">WORKSPACE</div>

      <nav className="sidebar-navigation">
        {menuItems.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;

          return (
            <button
              key={item.id}
              className={`sidebar-link ${active ? "active" : ""}`}
              onClick={() => setActivePage(item.id)}
            >
              <Icon size={19} strokeWidth={1.8} />
              <span>{item.label}</span>

              {active && (
                <ChevronRight className="sidebar-chevron" size={16} />
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-divider" />

      <div className="sidebar-section-label">GENERAL</div>

      <nav className="sidebar-navigation">
        <button
          className={`sidebar-link ${activePage === "about" ? "active" : ""}`}
          onClick={() => setActivePage("about")}
        >
          <Info size={19} strokeWidth={1.8} />
          <span>About MolGNN</span>
        </button>

        <button
          className={`sidebar-link ${activePage === "settings" ? "active" : ""}`}
          onClick={() => setActivePage("settings")}
        >
          <Settings size={19} strokeWidth={1.8} />
          <span>Settings</span>
        </button>
      </nav>

      <div className="sidebar-bottom">
        <div className="sidebar-project-card">
          <div className="project-card-icon">
            <Dna size={20} />
          </div>

          <div>
            <strong>Research Project</strong>
            <span>GNN Molecular Analysis</span>
          </div>
        </div>

        <div className="sidebar-version">MolGNN · Version 1.0</div>
      </div>
    </motion.aside>
  );
}
