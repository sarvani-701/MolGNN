  import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  Clock,
  FlaskConical,
  Search,
  Trash2,
  Info,
} from "lucide-react";

import {
  loadAnalysisHistory,
  clearAnalysisHistory,
  ANALYSIS_HISTORY_EVENT,
} from "../services/analysisHistory";

export default function AnalysisHistory() {
  const [history, setHistory] = useState(() => loadAnalysisHistory());
  const [search, setSearch] = useState("");

  useEffect(() => {
    const refreshHistory = () => {
      setHistory(loadAnalysisHistory());
    };

    refreshHistory();

    window.addEventListener(ANALYSIS_HISTORY_EVENT, refreshHistory);
    window.addEventListener("focus", refreshHistory);

    return () => {
      window.removeEventListener(ANALYSIS_HISTORY_EVENT, refreshHistory);
      window.removeEventListener("focus", refreshHistory);
    };
  }, []);

  const filteredHistory = useMemo(() => {
    const query = search.trim().toLowerCase();

    return [...history]
      .filter((record) =>
        (record.smiles || "").toLowerCase().includes(query)
      )
      .sort(
        (a, b) =>
          new Date(b.createdAt).getTime() -
          new Date(a.createdAt).getTime()
      );
  }, [history, search]);

  const handleClearHistory = () => {
    if (!history.length) return;

    if (window.confirm("Clear all saved molecular analyses?")) {
      clearAnalysisHistory();
      setHistory([]);
    }
  };

  const formatDate = (date) => {
    const parsed = new Date(date);

    if (!date || Number.isNaN(parsed.getTime())) {
      return "Date unavailable";
    }

    return parsed.toLocaleString();
  };

  return (
    <div className="history-page">
      <motion.div
        className="history-header"
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="history-eyebrow">
          <Clock size={14} />
          MOLECULAR ANALYSIS RECORDS
        </div>

        <h1>Analysis History</h1>
        <p>Review molecules previously analyzed with MolGNN.</p>
      </motion.div>

      <div className="history-count">
        {history.length} saved{" "}
        {history.length === 1 ? "analysis" : "analyses"}
      </div>

      <div className="history-toolbar">
        <div className="history-search">
          <Search size={17} />
          <input
            type="text"
            placeholder="Search by SMILES..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>

        <button
          className="history-clear-button"
          onClick={handleClearHistory}
          disabled={history.length === 0}
        >
          <Trash2 size={15} />
          Clear history
        </button>
      </div>

      {filteredHistory.length === 0 ? (
        <div className="history-empty">
          <FlaskConical size={34} />

          <h3>
            {history.length === 0
              ? "No analysis history yet"
              : "No matching molecules"}
          </h3>

          <p>
            {history.length === 0
              ? "Analyze a molecule on the Dashboard. Your results will appear here."
              : "Try searching with a different SMILES string."}
          </p>
        </div>
      ) : (
        <div className="history-list">
          {filteredHistory.map((record, index) => (
            <motion.article
              className="history-card"
              key={record.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: index * 0.035 }}
            >
              <div className="history-card-icon">
                <FlaskConical size={22} />
              </div>

              <div className="history-card-content">
                <div className="history-card-top">
                  <div>
                    <span className="history-molecule-label">
                      MOLECULE
                    </span>
                    <h3>{record.smiles || "Unknown molecule"}</h3>
                  </div>

                  <span className="history-timestamp">
                    <Clock size={13} />
                    {formatDate(record.createdAt)}
                  </span>
                </div>

                <div className="history-card-stats">
                  <div>
                    <span>Predicted LogS</span>
                    <strong>
                      {typeof record.predictedLogS === "number"
                        ? record.predictedLogS.toFixed(3)
                        : "N/A"}
                    </strong>
                  </div>

                  <div>
                    <span>Tox21 assays</span>
                    <strong>{record.assayCount ?? 0}</strong>
                  </div>
                </div>
              </div>
            </motion.article>
          ))}
        </div>
      )}

      <div className="history-note">
        <Info size={15} />
        <span>
          History is stored in this browser on this device. Clearing browser
          site data may remove these records.
        </span>
      </div>
    </div>
  );
}
