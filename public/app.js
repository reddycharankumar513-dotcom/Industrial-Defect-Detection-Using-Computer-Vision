import {
  analyzePartCanvas,
  generateSyntheticPartCanvas,
  loadImageFileToCanvas,
  renderHeatmapCanvas,
  renderOverlayCanvas
} from "./cv-engine.js";

const state = {
  threshold: 0.5,
  alpha: 0.45,
  currentCanvas: null,
  currentSaliency: null,
  currentFilename: null,
  currentResult: null,
  batchRecords: []
};

// Navigation
const navButtons = document.querySelectorAll(".nav-btn");
const viewPanels = document.querySelectorAll(".view-panel");

navButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    navButtons.forEach((b) => b.classList.toggle("active", b === btn));
    viewPanels.forEach((p) => p.classList.toggle("active", p.id === `view-${target}`));
  });
});

// Threshold Slider
const thresholdSlider = document.getElementById("threshold-slider");
const thresholdDisplay = document.getElementById("threshold-display");

thresholdSlider.addEventListener("input", async () => {
  state.threshold = Number(thresholdSlider.value);
  thresholdDisplay.textContent = state.threshold.toFixed(2);
  if (state.currentCanvas && state.currentFeatures) {
    await runSingleClassification(state.currentFilename, state.currentFeatures);
  }
});

// Alpha Slider (Explainability)
const alphaSlider = document.getElementById("alpha-slider");
const alphaDisplay = document.getElementById("alpha-display");

alphaSlider.addEventListener("input", () => {
  state.alpha = Number(alphaSlider.value);
  alphaDisplay.textContent = state.alpha.toFixed(2);
  refreshExplainabilityCanvases();
});

function copyCanvas(srcCanvas, destCanvas) {
  const ctx = destCanvas.getContext("2d");
  ctx.clearRect(0, 0, destCanvas.width, destCanvas.height);
  ctx.drawImage(srcCanvas, 0, 0, destCanvas.width, destCanvas.height);
}

/**
 * Call /api/inspect with extracted CV telemetry; falls back seamlessly if offline.
 */
async function inspectViaApi(filename, features, threshold) {
  try {
    const res = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, features, threshold })
    });
    if (res.ok) {
      return await res.json();
    }
  } catch {
    // Fallback below if opened without backend server
  }

  const rawScore =
    0.34 * features.edge_anomaly_ratio +
    0.32 * features.dark_cluster_ratio +
    0.20 * features.patch_variance_score +
    0.14 * features.peak_saliency;
  const pDefect = Math.min(0.995, Math.max(0.005, 1 / (1 + Math.exp(-(rawScore - 0.28) * 10.5))));
  const pGood = 1 - pDefect;
  const predIndex = pGood >= threshold ? 1 : 0;
  return {
    filename,
    pred_class: predIndex === 1 ? "good" : "defect",
    pred_index: predIndex,
    confidence: predIndex === 1 ? pGood : pDefect,
    threshold_applied: threshold,
    probabilities: { defect: pDefect, good: pGood },
    defect_signature: predIndex === 1 ? "Nominal Uniform Grain" : "Surface Anomaly Detected"
  };
}

async function runSingleInspectionFromCanvas(canvas, filename, validationSummary) {
  state.currentCanvas = canvas;
  state.currentFilename = filename;

  const previewCanvas = document.getElementById("single-preview-canvas");
  copyCanvas(canvas, previewCanvas);

  const msgEl = document.getElementById("single-validation-msg");
  msgEl.textContent = validationSummary;
  msgEl.style.color = "#166534";

  const { features, saliencyGrid } = analyzePartCanvas(canvas);
  state.currentFeatures = features;
  state.currentSaliency = saliencyGrid;

  await runSingleClassification(filename, features);
  refreshExplainabilityCanvases();
}

async function runSingleClassification(filename, features) {
  const result = await inspectViaApi(filename, features, state.threshold);
  state.currentResult = result;

  document.getElementById("single-result-empty").style.display = "none";
  document.getElementById("single-result-body").style.display = "block";

  const badgeEl = document.getElementById("single-badge");
  badgeEl.innerHTML = "";
  const badge = document.createElement("div");
  if (result.pred_class === "defect") {
    badge.className = "badge-defect";
    badge.textContent = "DEFECT DETECTED: DEFECT";
  } else {
    badge.className = "badge-good";
    badge.textContent = "NOMINAL PART: GOOD";
  }
  badgeEl.appendChild(badge);

  document.getElementById("single-confidence").textContent = `${(result.confidence * 100).toFixed(2)}%`;
  document.getElementById("single-threshold-applied").textContent = Number(result.threshold_applied).toFixed(2);
  document.getElementById("single-signature").textContent = result.defect_signature || "-";

  const pDef = (result.probabilities.defect * 100).toFixed(1);
  const pGood = (result.probabilities.good * 100).toFixed(1);
  document.getElementById("prob-defect-text").textContent = `${pDef}%`;
  document.getElementById("prob-good-text").textContent = `${pGood}%`;
  document.getElementById("prob-defect-bar").style.width = `${pDef}%`;
  document.getElementById("prob-good-bar").style.width = `${pGood}%`;

  document.getElementById("tel-edge").textContent = features.edge_anomaly_ratio.toFixed(4);
  document.getElementById("tel-dark").textContent = features.dark_cluster_ratio.toFixed(4);
  document.getElementById("tel-patch").textContent = features.patch_variance_score.toFixed(4);
  document.getElementById("tel-saliency").textContent = features.peak_saliency.toFixed(4);

  const overlay = renderOverlayCanvas(state.currentCanvas, state.currentSaliency, 0.45);
  copyCanvas(overlay, document.getElementById("single-overlay-canvas"));
}

function refreshExplainabilityCanvases() {
  if (!state.currentCanvas || !state.currentSaliency) return;

  copyCanvas(state.currentCanvas, document.getElementById("expl-orig-canvas"));
  const heatCanvas = renderHeatmapCanvas(state.currentSaliency, 224, 224);
  copyCanvas(heatCanvas, document.getElementById("expl-heat-canvas"));
  const overlayCanvas = renderOverlayCanvas(state.currentCanvas, state.currentSaliency, state.alpha);
  copyCanvas(overlayCanvas, document.getElementById("expl-overlay-canvas"));

  if (state.currentResult) {
    document.getElementById("expl-pred-label").textContent = `${state.currentResult.pred_class.toUpperCase()} (${(state.currentResult.confidence * 100).toFixed(1)}%)`;
  }
}

// Single file upload & drag-drop
const singleDropzone = document.getElementById("single-dropzone");
const singleFileInput = document.getElementById("single-file-input");

async function handleSingleFile(file) {
  const msgEl = document.getElementById("single-validation-msg");
  try {
    const { canvas, metadata } = await loadImageFileToCanvas(file);
    await runSingleInspectionFromCanvas(
      canvas,
      metadata.filename,
      `Image Validated: ${metadata.filename} (${metadata.width}×${metadata.height} px)`
    );
  } catch (err) {
    msgEl.textContent = `Image Format Validation Failed: ${err.message}`;
    msgEl.style.color = "#c62828";
  }
}

singleFileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleSingleFile(e.target.files[0]);
});

singleDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  singleDropzone.classList.add("dragover");
});

singleDropzone.addEventListener("dragleave", () => {
  singleDropzone.classList.remove("dragover");
});

singleDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  singleDropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.[0]) handleSingleFile(e.dataTransfer.files[0]);
});

// Synthetic specimen generators
document.querySelectorAll("[data-synth]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const variant = btn.dataset.synth;
    const canvas = generateSyntheticPartCanvas(variant);
    await runSingleInspectionFromCanvas(
      canvas,
      `synthetic_${variant}_224x224.png`,
      `Synthetic Specimen Generated: ${variant.toUpperCase()} (224×224 px)`
    );
  });
});

document.getElementById("expl-file-input").addEventListener("change", (e) => {
  if (e.target.files?.[0]) handleSingleFile(e.target.files[0]);
});

document.querySelectorAll("[data-expl-synth]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const variant = btn.dataset.explSynth;
    const canvas = generateSyntheticPartCanvas(variant);
    await runSingleInspectionFromCanvas(
      canvas,
      `synthetic_${variant}_224x224.png`,
      `Synthetic Specimen Generated: ${variant.toUpperCase()} (224×224 px)`
    );
  });
});

// Batch Inspection
const batchFileInput = document.getElementById("batch-file-input");
const batchDropzone = document.getElementById("batch-dropzone");
const batchFilter = document.getElementById("batch-filter");
const exportCsvBtn = document.getElementById("btn-export-csv");

async function processBatchItems(items) {
  const progressWrap = document.getElementById("batch-progress-wrap");
  const progressBar = document.getElementById("batch-progress-bar");
  progressWrap.style.display = "block";
  progressBar.style.width = "0%";

  const records = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    if (item.error) {
      records.push({
        filename: item.filename,
        status: "VALIDATION_FAILED",
        predicted_class: "ERROR",
        confidence: 0,
        notes: item.error
      });
    } else {
      const { features } = analyzePartCanvas(item.canvas);
      const res = await inspectViaApi(item.filename, features, state.threshold);
      records.push({
        filename: item.filename,
        status: "PROCESSED",
        predicted_class: res.pred_class,
        confidence: Number((res.confidence * 100).toFixed(2)),
        notes: `P(defect)=${res.probabilities.defect.toFixed(3)} | ${res.defect_signature}`
      });
    }
    progressBar.style.width = `${Math.round(((i + 1) / items.length) * 100)}%`;
  }

  state.batchRecords = records;
  renderBatchSummary();
  renderBatchTable();
  document.getElementById("batch-results-section").style.display = "block";
  exportCsvBtn.disabled = records.length === 0;
}

async function handleBatchFiles(fileList) {
  const items = [];
  for (const file of fileList) {
    try {
      const { canvas } = await loadImageFileToCanvas(file);
      items.push({ filename: file.name, canvas });
    } catch (err) {
      items.push({ filename: file.name, error: err.message });
    }
  }
  await processBatchItems(items);
}

batchFileInput.addEventListener("change", (e) => {
  if (e.target.files?.length) handleBatchFiles(e.target.files);
});

batchDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  batchDropzone.classList.add("dragover");
});

batchDropzone.addEventListener("dragleave", () => {
  batchDropzone.classList.remove("dragover");
});

batchDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  batchDropzone.classList.remove("dragover");
  if (e.dataTransfer.files?.length) handleBatchFiles(e.dataTransfer.files);
});

document.getElementById("btn-generate-batch").addEventListener("click", async () => {
  const variants = [
    "nominal", "nominal", "scratch", "nominal",
    "pit", "nominal", "inclusion", "nominal",
    "patch", "nominal", "scratch", "nominal"
  ];
  const items = variants.map((v, idx) => ({
    filename: `lot_part_${String(idx + 1).padStart(2, "0")}_${v}.png`,
    canvas: generateSyntheticPartCanvas(v)
  }));
  await processBatchItems(items);
});

function renderBatchSummary() {
  const processed = state.batchRecords.filter((r) => r.status === "PROCESSED");
  const defects = processed.filter((r) => r.predicted_class !== "good");
  const goodCount = processed.length - defects.length;
  const defectRate = processed.length > 0 ? (defects.length / processed.length) * 100 : 0;
  const avgConf =
    processed.length > 0
      ? processed.reduce((acc, r) => acc + r.confidence, 0) / processed.length
      : 0;

  document.getElementById("batch-kpi-total").textContent = String(state.batchRecords.length);
  document.getElementById("batch-kpi-good").textContent = String(goodCount);
  document.getElementById("batch-kpi-defect").textContent = String(defects.length);
  document.getElementById("batch-kpi-rate").textContent = `${defectRate.toFixed(1)}% defect rate`;
  document.getElementById("batch-kpi-conf").textContent = `${avgConf.toFixed(1)}%`;
}

function renderBatchTable() {
  const mode = batchFilter.value;
  let filtered = state.batchRecords;
  if (mode === "defect") {
    filtered = filtered.filter((r) => r.status === "PROCESSED" && r.predicted_class !== "good");
  } else if (mode === "good") {
    filtered = filtered.filter((r) => r.status === "PROCESSED" && r.predicted_class === "good");
  } else if (mode === "error") {
    filtered = filtered.filter((r) => r.status !== "PROCESSED");
  }

  const tbody = document.getElementById("batch-table-body");
  tbody.innerHTML = "";

  for (const row of filtered) {
    const tr = document.createElement("tr");

    const tdFile = document.createElement("td");
    tdFile.textContent = row.filename;

    const tdStatus = document.createElement("td");
    tdStatus.textContent = row.status;

    const tdPred = document.createElement("td");
    const tag = document.createElement("span");
    tag.className = row.predicted_class === "good" ? "tag tag-good" : "tag tag-defect";
    tag.textContent = row.predicted_class.toUpperCase();
    tdPred.appendChild(tag);

    const tdConf = document.createElement("td");
    tdConf.textContent = `${row.confidence}%`;

    const tdNotes = document.createElement("td");
    tdNotes.textContent = row.notes;

    tr.append(tdFile, tdStatus, tdPred, tdConf, tdNotes);
    tbody.appendChild(tr);
  }
}

batchFilter.addEventListener("change", renderBatchTable);

exportCsvBtn.addEventListener("click", () => {
  if (!state.batchRecords.length) return;
  const headers = ["filename", "status", "predicted_class", "confidence", "notes"];
  const escapeCsv = (val) => `"${String(val).replaceAll('"', '""')}"`;
  const lines = [
    headers.join(","),
    ...state.batchRecords.map((r) => headers.map((h) => escapeCsv(r[h])).join(","))
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "industrial_defect_inspection_results.csv";
  link.click();
  URL.revokeObjectURL(url);
});

// SVG Line Chart Helper for Training History
function renderLineChart(svgId, seriesA, seriesB, labelA, labelB, yMin = 0, yMax = 1) {
  const svg = document.getElementById(svgId);
  if (!svg || !seriesA?.length) return;

  const w = 500;
  const h = 240;
  const padL = 48;
  const padR = 20;
  const padT = 20;
  const padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const count = Math.max(seriesA.length, seriesB?.length || 0);
  const autoMax = Math.max(yMax, ...seriesA, ...(seriesB || [0]));
  const autoMin = Math.min(yMin, ...seriesA, ...(seriesB || [autoMax]));
  const span = Math.max(1e-4, autoMax - autoMin);

  const toX = (idx) => (count <= 1 ? padL + plotW / 2 : padL + (idx / (count - 1)) * plotW);
  const toY = (val) => padT + plotH - ((val - autoMin) / span) * plotH;

  const pointsFor = (arr) =>
    arr.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  let gridHtml = "";
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * plotH;
    const val = autoMax - (i / 4) * span;
    gridHtml += `<line x1="${padL}" y1="${gy}" x2="${w - padR}" y2="${gy}" stroke="#e2e8f0" stroke-width="1" />`;
    gridHtml += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(2)}</text>`;
  }

  let xLabels = "";
  for (let i = 0; i < count; i++) {
    xLabels += `<text x="${toX(i)}" y="${h - 10}" text-anchor="middle" font-size="11" fill="#64748b">Ep ${i + 1}</text>`;
  }

  const dotsA = seriesA
    .map((v, i) => `<circle cx="${toX(i)}" cy="${toY(v)}" r="4" fill="#2563eb" />`)
    .join("");
  const dotsB = (seriesB || [])
    .map((v, i) => `<circle cx="${toX(i)}" cy="${toY(v)}" r="4" fill="#dc2626" />`)
    .join("");

  svg.innerHTML = `
    ${gridHtml}
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="#94a3b8" />
    <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#94a3b8" />
    ${xLabels}
    <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="${pointsFor(seriesA)}" />
    ${seriesB?.length ? `<polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="${pointsFor(seriesB)}" />` : ""}
    ${dotsA}
    ${dotsB}
    <rect x="${padL + 10}" y="8" width="10" height="10" fill="#2563eb" rx="2" />
    <text x="${padL + 25}" y="17" font-size="11" fill="#0f172a">${labelA}</text>
    <rect x="${padL + 120}" y="8" width="10" height="10" fill="#dc2626" rx="2" />
    <text x="${padL + 135}" y="17" font-size="11" fill="#0f172a">${labelB}</text>
  `;
}

// Bootstrap API Health & Evaluation Artifacts
async function initDashboard() {
  try {
    const healthRes = await fetch("/api/health");
    if (healthRes.ok) {
      const h = await healthRes.json();
      document.getElementById("api-status-text").textContent = `Online (${h.platform})`;
      document.getElementById("meta-arch").textContent = h.architecture;
      document.getElementById("meta-classes").textContent = (h.classes || []).join(", ");
      document.getElementById("meta-engine").textContent = h.inference_engine;
    } else {
      document.getElementById("api-status-text").textContent = "Static Mode";
    }
  } catch {
    document.getElementById("api-status-text").textContent = "Offline Preview";
  }

  try {
    const artRes = await fetch("/api/artifacts");
    let data = null;
    if (artRes.ok) {
      data = await artRes.json();
    } else {
      const [ev, hist] = await Promise.all([
        fetch("/artifacts/eval_metrics.json").then((r) => (r.ok ? r.json() : null)),
        fetch("/artifacts/training_history.json").then((r) => (r.ok ? r.json() : null))
      ]);
      data = {
        eval_metrics: ev,
        training_history: hist,
        assets: {
          confusion_matrix_url: "/artifacts/confusion_matrix.png",
          roc_curve_url: "/artifacts/roc_curve.png"
        }
      };
    }

    if (data?.eval_metrics) {
      const ev = data.eval_metrics;
      document.getElementById("eval-samples").textContent = String(ev.total_samples ?? "-");
      document.getElementById("eval-accuracy").textContent = `${((ev.accuracy ?? 0) * 100).toFixed(2)}%`;
      document.getElementById("eval-precision").textContent = (ev.precision_macro ?? 0).toFixed(4);
      document.getElementById("eval-recall").textContent = (ev.recall_macro ?? 0).toFixed(4);
      document.getElementById("eval-f1-auc").textContent = `${(ev.f1_macro ?? 0).toFixed(2)} / ${(ev.roc_auc ?? 0).toFixed(2)}`;

      const misBanner = document.getElementById("eval-misclassified-banner");
      if ((ev.total_misclassified ?? 0) === 0) {
        misBanner.className = "badge-good";
        misBanner.textContent = "Zero misclassifications on held-out evaluation split (0 False Negatives, 0 False Positives)";
      } else {
        misBanner.className = "badge-defect";
        misBanner.textContent = `Misclassified: ${ev.total_misclassified} (FN: ${ev.false_negatives_count}, FP: ${ev.false_positives_count})`;
      }

      const tbody = document.getElementById("eval-perclass-body");
      tbody.innerHTML = "";
      for (const [cls, metrics] of Object.entries(ev.per_class || {})) {
        const tr = document.createElement("tr");
        const tdCls = document.createElement("td");
        tdCls.textContent = cls;
        const tdP = document.createElement("td");
        tdP.textContent = Number(metrics.precision).toFixed(4);
        const tdR = document.createElement("td");
        tdR.textContent = Number(metrics.recall).toFixed(4);
        const tdF1 = document.createElement("td");
        tdF1.textContent = Number(metrics.f1_score).toFixed(4);
        const tdSup = document.createElement("td");
        tdSup.textContent = String(metrics.support);
        tr.append(tdCls, tdP, tdR, tdF1, tdSup);
        tbody.appendChild(tr);
      }
    }

    if (data?.assets?.confusion_matrix_url) {
      document.getElementById("eval-cm-img").src = data.assets.confusion_matrix_url;
    }
    if (data?.assets?.roc_curve_url) {
      document.getElementById("eval-roc-img").src = data.assets.roc_curve_url;
    }

    if (data?.training_history) {
      const h = data.training_history;
      renderLineChart("chart-loss", h.loss, h.val_loss, "Train Loss", "Val Loss", 0, 0.1);
      renderLineChart("chart-acc", h.accuracy, h.val_accuracy, "Train Accuracy", "Val Accuracy", 0.9, 1.0);
    }
  } catch (err) {
    console.warn("Could not load artifacts:", err);
  }

  // Generate an initial nominal sample so the dashboard looks immediately alive
  const initialCanvas = generateSyntheticPartCanvas("scratch");
  await runSingleInspectionFromCanvas(
    initialCanvas,
    "demo_scratch_specimen.png",
    "Initial Demo Specimen Loaded: SCRATCH (224×224 px)"
  );
}

initDashboard();
