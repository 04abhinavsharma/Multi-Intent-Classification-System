import "server-only";

// Path constants for the Python FastAPI service. Keep these aligned with the
// router definitions on the Python side (src/techathon/api/routes/*).
export const PYTHON_ENDPOINTS = {
  health: "/api/health",
  classify: "/api/classify",
  refine: "/api/refine",
  plan: "/api/plan",
  pipeline: "/api/pipeline",
  dispatch: "/api/dispatch",
  dispatchWave: "/api/dispatch-wave",
  merge: "/api/merge",
  execute: "/api/execute",
} as const;
