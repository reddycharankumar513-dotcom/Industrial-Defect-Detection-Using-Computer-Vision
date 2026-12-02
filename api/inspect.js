import { readJsonArtifact, readJsonBody, sendJson } from "./_lib/artifacts.js";

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

/**
 * Evaluate extracted computer-vision surface telemetry against the decision threshold.
 *
 * Mirrors the Python decision semantics:
 *   P(good) >= threshold -> "good" (nominal)
 *   P(good) <  threshold -> "defect"
 */
export function evaluateSurfaceFeatures(features, threshold = 0.5) {
  const edgeAnomalyRatio = clamp(Number(features.edge_anomaly_ratio ?? 0), 0, 1);
  const darkClusterRatio = clamp(Number(features.dark_cluster_ratio ?? 0), 0, 1);
  const patchVarianceScore = clamp(Number(features.patch_variance_score ?? 0), 0, 1);
  const peakSaliency = clamp(Number(features.peak_saliency ?? 0), 0, 1);

  // Weighted surface anomaly index calibrated for brushed metallic & machined parts
  const rawDefectScore =
    0.34 * edgeAnomalyRatio +
    0.32 * darkClusterRatio +
    0.20 * patchVarianceScore +
    0.14 * peakSaliency;

  // Smooth logistic mapping centered around empirical defect separation point (0.28)
  const logit = (rawDefectScore - 0.28) * 10.5;
  const pDefect = clamp(1 / (1 + Math.exp(-logit)), 0.005, 0.995);
  const pGood = 1.0 - pDefect;

  const appliedThreshold = clamp(Number(threshold) || 0.5, 0.05, 0.95);
  const predIndex = pGood >= appliedThreshold ? 1 : 0;
  const predClass = predIndex === 1 ? "good" : "defect";
  const confidence = predIndex === 1 ? pGood : pDefect;

  let defectSignature = "Nominal Uniform Grain";
  if (predClass === "defect") {
    if (darkClusterRatio >= edgeAnomalyRatio && darkClusterRatio >= patchVarianceScore) {
      defectSignature = "Inclusion / Pitting Anomaly";
    } else if (edgeAnomalyRatio >= patchVarianceScore) {
      defectSignature = "Linear Scratch / Edge Discontinuity";
    } else {
      defectSignature = "Surface Patch / Thermal Discoloration";
    }
  }

  return {
    pred_class: predClass,
    pred_index: predIndex,
    confidence: Number(confidence.toFixed(4)),
    threshold_applied: appliedThreshold,
    probabilities: {
      defect: Number(pDefect.toFixed(4)),
      good: Number(pGood.toFixed(4))
    },
    defect_signature: defectSignature,
    anomaly_index: Number(rawDefectScore.toFixed(4)),
    is_binary: true
  };
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return sendJson(res, 405, { error: "Method not allowed. Use POST." });
  }

  let body;
  try {
    body = await readJsonBody(req);
  } catch (err) {
    return sendJson(res, 400, { error: `Invalid JSON body: ${err.message}` });
  }

  const labels = readJsonArtifact("class_labels.json", { default_threshold: 0.5 });
  const defaultThreshold = labels?.default_threshold ?? 0.5;

  // Support either single { features, threshold } or batch { items: [...] }
  if (Array.isArray(body.items)) {
    const threshold = body.threshold ?? defaultThreshold;
    const results = body.items.slice(0, 200).map((item) => ({
      filename: String(item.filename || "unknown"),
      ...evaluateSurfaceFeatures(item.features || {}, threshold)
    }));
    return sendJson(res, 200, { count: results.length, results });
  }

  if (!body.features || typeof body.features !== "object") {
    return sendJson(res, 400, {
      error: "Request must contain 'features' object or 'items' array."
    });
  }

  const threshold = body.threshold ?? defaultThreshold;
  const evaluation = evaluateSurfaceFeatures(body.features, threshold);

  return sendJson(res, 200, {
    filename: String(body.filename || "uploaded_part"),
    ...evaluation,
    engine: "vercel-surface-cv-v1"
  });
}
