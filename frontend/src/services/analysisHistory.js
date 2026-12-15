const HISTORY_KEY = "molgnn-analysis-history";
const HISTORY_EVENT = "molgnn-history-updated";

export function loadAnalysisHistory() {
  try {
    const saved = localStorage.getItem(HISTORY_KEY);

    if (!saved) return [];

    const parsed = JSON.parse(saved);

    return Array.isArray(parsed) ? parsed : [];
  } catch (error) {
    console.error("Could not load analysis history:", error);
    return [];
  }
}

export function saveAnalysisHistory(record) {
  try {
    const history = loadAnalysisHistory();

    const newRecord = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      smiles: record.smiles,
      predictedLogS: record.predictedLogS,
      assayCount: record.assayCount,
      createdAt: new Date().toISOString(),
    };

    const updatedHistory = [newRecord, ...history].slice(0, 100);

    localStorage.setItem(HISTORY_KEY, JSON.stringify(updatedHistory));

    // Notify the history page immediately.
    window.dispatchEvent(new Event(HISTORY_EVENT));

    return newRecord;
  } catch (error) {
    console.error("Could not save analysis history:", error);
    throw error;
  }
}

export function clearAnalysisHistory() {
  localStorage.removeItem(HISTORY_KEY);
  window.dispatchEvent(new Event(HISTORY_EVENT));
}

export const ANALYSIS_HISTORY_EVENT = HISTORY_EVENT;