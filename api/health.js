import { readJsonArtifact, resolveArtifactPath, sendJson } from "./_lib/artifacts.js";

export default async function handler(req, res) {
  if (req.method !== "GET") {
    return sendJson(res, 405, { error: "Method not allowed" });
  }

  const config = readJsonArtifact("config.json", {});
  const labels = readJsonArtifact("class_labels.json", {});
  const hasKerasModel = resolveArtifactPath("defect_classifier.keras") !== null;

  return sendJson(res, 200, {
    status: "ok",
    platform: process.env.VERCEL ? "vercel-serverless" : "local-node",
    inference_engine: hasKerasModel
      ? "keras-local"
      : "surface-cv-edge-analyzer",
    architecture: config?.architecture || "MobileNetV2",
    classes: labels?.classes || ["defect", "good"],
    is_binary: labels?.is_binary ?? true,
    default_threshold: labels?.default_threshold ?? 0.5,
    timestamp: new Date().toISOString()
  });
}
