import fs from "node:fs";
import path from "node:path";

const DEFAULT_LABELS = {
  classes: ["defect", "good"],
  class_to_idx: { defect: 0, good: 1 },
  idx_to_class: { "0": "defect", "1": "good" },
  is_binary: true,
  input_shape: [224, 224, 3],
  default_threshold: 0.5
};

/**
 * Resolve an artifact file from either `artifacts/` or `public/artifacts/`.
 */
export function resolveArtifactPath(filename) {
  const candidates = [
    path.join(process.cwd(), "artifacts", filename),
    path.join(process.cwd(), "public", "artifacts", filename)
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return null;
}

/**
 * Safely read and parse a JSON artifact file.
 */
export function readJsonArtifact(filename, fallback = null) {
  const filePath = resolveArtifactPath(filename);
  if (!filePath) return fallback;
  try {
    const raw = fs.readFileSync(filePath, "utf-8");
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

/**
 * Load all dashboard JSON artifacts with safe defaults.
 */
export function loadAllArtifacts() {
  const labels = readJsonArtifact("class_labels.json", DEFAULT_LABELS);
  const config = readJsonArtifact("config.json", null);
  const evalMetrics = readJsonArtifact("eval_metrics.json", null);
  const trainingHistory = readJsonArtifact("training_history.json", null);

  const hasConfusionMatrix = resolveArtifactPath("confusion_matrix.png") !== null;
  const hasRocCurve = resolveArtifactPath("roc_curve.png") !== null;
  const hasKerasModel = resolveArtifactPath("defect_classifier.keras") !== null;

  return {
    labels,
    config,
    eval_metrics: evalMetrics,
    training_history: trainingHistory,
    assets: {
      confusion_matrix_url: hasConfusionMatrix ? "/artifacts/confusion_matrix.png" : null,
      roc_curve_url: hasRocCurve ? "/artifacts/roc_curve.png" : null,
      keras_model_present: hasKerasModel
    }
  };
}

/**
 * Send JSON consistently in both Vercel runtime and standard Node http.ServerResponse.
 */
export function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.statusCode = statusCode;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(body);
}

/**
 * Parse JSON request body safely whether pre-parsed by Vercel or streamed in Node.
 */
export async function readJsonBody(req) {
  if (req.body && typeof req.body === "object") {
    return req.body;
  }
  if (typeof req.body === "string") {
    return JSON.parse(req.body || "{}");
  }

  const chunks = [];
  let totalBytes = 0;
  const MAX_BYTES = 1024 * 1024; // 1 MB limit for telemetry payloads

  for await (const chunk of req) {
    totalBytes += chunk.length;
    if (totalBytes > MAX_BYTES) {
      throw new Error("Payload exceeds 1 MB limit");
    }
    chunks.push(chunk);
  }

  const raw = Buffer.concat(chunks).toString("utf-8").trim();
  if (!raw) return {};
  return JSON.parse(raw);
}
