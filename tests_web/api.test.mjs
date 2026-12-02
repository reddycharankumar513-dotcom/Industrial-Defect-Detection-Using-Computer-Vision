import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { Readable } from "node:stream";

import healthHandler from "../api/health.js";
import artifactsHandler from "../api/artifacts.js";
import inspectHandler, { evaluateSurfaceFeatures } from "../api/inspect.js";

function createMockReq(method = "GET", bodyObj = null) {
  const payload = bodyObj ? JSON.stringify(bodyObj) : "";
  const stream = Readable.from(payload ? [Buffer.from(payload, "utf-8")] : []);
  stream.method = method;
  stream.headers = { "content-type": "application/json" };
  return stream;
}

function createMockRes() {
  const headers = {};
  let rawBody = "";
  return {
    statusCode: 200,
    setHeader(key, val) {
      headers[key.toLowerCase()] = val;
    },
    end(chunk = "") {
      rawBody += chunk;
    },
    json() {
      return JSON.parse(rawBody);
    },
    headers
  };
}

test("GET /api/health returns service status and model metadata", async () => {
  const req = createMockReq("GET");
  const res = createMockRes();
  await healthHandler(req, res);
  assert.equal(res.statusCode, 200);
  const body = res.json();
  assert.equal(body.status, "ok");
  assert.equal(body.architecture, "MobileNetV2");
  assert.deepEqual(body.classes, ["defect", "good"]);
});

test("GET /api/artifacts loads eval_metrics and training_history", async () => {
  const req = createMockReq("GET");
  const res = createMockRes();
  await artifactsHandler(req, res);
  assert.equal(res.statusCode, 200);
  const body = res.json();
  assert.ok(body.eval_metrics);
  assert.equal(body.eval_metrics.total_samples, 300);
  assert.ok(body.training_history);
  assert.equal(body.assets.confusion_matrix_url, "/artifacts/confusion_matrix.png");
});

test("evaluateSurfaceFeatures classifies clean vs defective telemetry and respects threshold", () => {
  const clean = evaluateSurfaceFeatures(
    { edge_anomaly_ratio: 0.02, dark_cluster_ratio: 0.01, patch_variance_score: 0.02, peak_saliency: 0.05 },
    0.5
  );
  assert.equal(clean.pred_class, "good");
  assert.ok(clean.probabilities.good > 0.8);

  const scratch = evaluateSurfaceFeatures(
    { edge_anomaly_ratio: 0.72, dark_cluster_ratio: 0.35, patch_variance_score: 0.4, peak_saliency: 0.65 },
    0.5
  );
  assert.equal(scratch.pred_class, "defect");
  assert.ok(scratch.probabilities.defect > 0.7);

  // Extreme safety threshold (0.99) flips borderline nominal to defect
  const strict = evaluateSurfaceFeatures(
    { edge_anomaly_ratio: 0.15, dark_cluster_ratio: 0.12, patch_variance_score: 0.1, peak_saliency: 0.2 },
    0.95
  );
  assert.equal(strict.pred_class, "defect");
});

test("POST /api/inspect handles single and batch inspection requests", async () => {
  const singleReq = createMockReq("POST", {
    filename: "part_01.png",
    threshold: 0.5,
    features: { edge_anomaly_ratio: 0.8, dark_cluster_ratio: 0.5, patch_variance_score: 0.4, peak_saliency: 0.7 }
  });
  const singleRes = createMockRes();
  await inspectHandler(singleReq, singleRes);
  assert.equal(singleRes.statusCode, 200);
  assert.equal(singleRes.json().pred_class, "defect");

  const batchReq = createMockReq("POST", {
    threshold: 0.5,
    items: [
      { filename: "a.png", features: { edge_anomaly_ratio: 0.01, dark_cluster_ratio: 0.01, patch_variance_score: 0.01, peak_saliency: 0.02 } },
      { filename: "b.png", features: { edge_anomaly_ratio: 0.75, dark_cluster_ratio: 0.65, patch_variance_score: 0.5, peak_saliency: 0.8 } }
    ]
  });
  const batchRes = createMockRes();
  await inspectHandler(batchReq, batchRes);
  assert.equal(batchRes.statusCode, 200);
  const batchBody = batchRes.json();
  assert.equal(batchBody.count, 2);
  assert.equal(batchBody.results[0].pred_class, "good");
  assert.equal(batchBody.results[1].pred_class, "defect");
});

test("build script copies artifact plots and metrics into public/artifacts", () => {
  const publicArtifacts = path.join(process.cwd(), "public", "artifacts");
  assert.ok(fs.existsSync(path.join(publicArtifacts, "eval_metrics.json")));
  assert.ok(fs.existsSync(path.join(publicArtifacts, "confusion_matrix.png")));
  assert.ok(fs.existsSync(path.join(publicArtifacts, "roc_curve.png")));
});
