/**
 * Client-side Computer Vision Surface Analyzer & Synthetic Part Generator.
 *
 * Ports the brushed-metal synthetic surface generator from `generate_sample_data.py`
 * and computes spatial Sobel gradient, local contrast, and dark-cluster features
 * along with a 28x28 saliency activation grid for visual explainability.
 */

export const TARGET_SIZE = 224;
export const SALIENCY_GRID = 28;
export const SUPPORTED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/bmp",
  "image/webp",
  "image/tiff"
]);

/**
 * Box-Muller Gaussian random helper.
 */
function randn(mean = 0, std = 1) {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + std * z;
}

function randInt(min, max) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function randFloat(min, max) {
  return min + Math.random() * (max - min);
}

function clampByte(v) {
  return Math.max(0, Math.min(255, Math.round(v)));
}

/**
 * Generate a 224x224 brushed metallic steel surface canvas with optional injected defect.
 * @param {"nominal"|"scratch"|"pit"|"inclusion"|"patch"} variant
 * @returns {HTMLCanvasElement}
 */
export function generateSyntheticPartCanvas(variant = "nominal") {
  const canvas = document.createElement("canvas");
  canvas.width = TARGET_SIZE;
  canvas.height = TARGET_SIZE;
  const ctx = canvas.getContext("2d");

  const baseGray = randInt(155, 185);
  ctx.fillStyle = `rgb(${baseGray}, ${baseGray}, ${baseGray})`;
  ctx.fillRect(0, 0, TARGET_SIZE, TARGET_SIZE);

  // Horizontal brushed steel striations
  const angle = randFloat(-4, 4);
  const lineCount = randInt(28, 45);
  for (let i = 0; i < lineCount; i++) {
    const y = randInt(0, TARGET_SIZE - 1);
    const delta = randInt(-14, 14);
    const shade = clampByte(baseGray + delta);
    ctx.strokeStyle = `rgba(${shade}, ${shade}, ${shade}, 0.55)`;
    ctx.lineWidth = randInt(1, 2);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(TARGET_SIZE, y + angle);
    ctx.stroke();
  }

  // Gaussian sensor noise + radial lighting vignette
  const imgData = ctx.getImageData(0, 0, TARGET_SIZE, TARGET_SIZE);
  const data = imgData.data;
  for (let y = 0; y < TARGET_SIZE; y++) {
    const ny = (y / (TARGET_SIZE - 1)) * 2 - 1;
    for (let x = 0; x < TARGET_SIZE; x++) {
      const nx = (x / (TARGET_SIZE - 1)) * 2 - 1;
      const vignette = 1.0 - 0.14 * (nx * nx + ny * ny);
      const idx = (y * TARGET_SIZE + x) * 4;
      const noise = randn(0, 3.6);
      const val = clampByte((data[idx] + noise) * vignette);
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Inject specific industrial defect pattern
  if (variant === "scratch") {
    const count = randInt(2, 3);
    for (let i = 0; i < count; i++) {
      const x1 = randInt(22, TARGET_SIZE - 22);
      const y1 = randInt(22, TARGET_SIZE - 22);
      const len = randInt(55, 145);
      const theta = randFloat(0, Math.PI * 2);
      const x2 = Math.max(4, Math.min(TARGET_SIZE - 4, x1 + len * Math.cos(theta)));
      const y2 = Math.max(4, Math.min(TARGET_SIZE - 4, y1 + len * Math.sin(theta)));
      const tone = randInt(18, 48);
      ctx.strokeStyle = `rgb(${tone}, ${tone}, ${tone})`;
      ctx.lineWidth = randFloat(1.8, 3.2);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
  } else if (variant === "pit") {
    const cx = randInt(50, TARGET_SIZE - 50);
    const cy = randInt(50, TARGET_SIZE - 50);
    const specks = randInt(18, 34);
    for (let i = 0; i < specks; i++) {
      const px = Math.max(4, Math.min(TARGET_SIZE - 4, cx + randn(0, 16)));
      const py = Math.max(4, Math.min(TARGET_SIZE - 4, cy + randn(0, 16)));
      const r = randFloat(1.5, 4.2);
      const tone = randInt(15, 45);
      ctx.fillStyle = `rgb(${tone}, ${tone}, ${tone})`;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (variant === "inclusion") {
    const cx = randInt(52, TARGET_SIZE - 52);
    const cy = randInt(52, TARGET_SIZE - 52);
    const tone = randInt(16, 42);
    ctx.fillStyle = `rgb(${tone}, ${tone}, ${tone})`;
    ctx.beginPath();
    const vertices = 8;
    for (let i = 0; i < vertices; i++) {
      const ang = (i * 2 * Math.PI) / vertices + randFloat(-0.2, 0.2);
      const rad = randFloat(11, 24);
      const vx = cx + rad * Math.cos(ang);
      const vy = cy + rad * Math.sin(ang);
      if (i === 0) ctx.moveTo(vx, vy);
      else ctx.lineTo(vx, vy);
    }
    ctx.closePath();
    ctx.fill();
  } else if (variant === "patch") {
    const cx = randInt(58, TARGET_SIZE - 58);
    const cy = randInt(58, TARGET_SIZE - 58);
    const rx = randInt(24, 42);
    const ry = randInt(20, 36);
    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, Math.max(rx, ry));
    grad.addColorStop(0, "rgba(65, 48, 38, 0.72)");
    grad.addColorStop(0.65, "rgba(85, 68, 55, 0.42)");
    grad.addColorStop(1, "rgba(95, 80, 70, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, randFloat(0, Math.PI), 0, Math.PI * 2);
    ctx.fill();
  }

  return canvas;
}

/**
 * Load an image File/Blob into a normalized 224x224 canvas and extract metadata.
 * @param {File|Blob} file
 */
export async function loadImageFileToCanvas(file) {
  if (!file || file.size === 0) {
    throw new Error("Empty image file received.");
  }

  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read image file."));
    reader.readAsDataURL(file);
  });

  const img = await new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Corrupt or unsupported image format."));
    image.src = dataUrl;
  });

  if (img.naturalWidth <= 0 || img.naturalHeight <= 0) {
    throw new Error("Invalid image dimensions (<= 0).");
  }

  const canvas = document.createElement("canvas");
  canvas.width = TARGET_SIZE;
  canvas.height = TARGET_SIZE;
  const ctx = canvas.getContext("2d");
  // Fill pure white background for RGBA alpha-compositing parity with preprocessing.py
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, TARGET_SIZE, TARGET_SIZE);
  ctx.drawImage(img, 0, 0, TARGET_SIZE, TARGET_SIZE);

  return {
    canvas,
    metadata: {
      filename: file.name || "part_image.png",
      width: img.naturalWidth,
      height: img.naturalHeight,
      filesize_bytes: file.size,
      type: file.type || "image/*"
    }
  };
}

/**
 * Analyze a 224x224 canvas to extract defect-sensitive CV telemetry and a 28x28 saliency grid.
 * @param {HTMLCanvasElement} canvas
 */
export function analyzePartCanvas(canvas) {
  const w = canvas.width;
  const h = canvas.height;
  const ctx = canvas.getContext("2d");
  const { data } = ctx.getImageData(0, 0, w, h);

  const gray = new Float32Array(w * h);
  let meanLuma = 0;
  for (let i = 0; i < w * h; i++) {
    const idx = i * 4;
    const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
    gray[i] = luma;
    meanLuma += luma;
  }
  meanLuma /= w * h;

  let varSum = 0;
  for (let i = 0; i < gray.length; i++) {
    const d = gray[i] - meanLuma;
    varSum += d * d;
  }
  const stdLuma = Math.sqrt(varSum / gray.length);

  // Compute Sobel gradient magnitude + local dark-spot deviation
  const saliencyRaw = new Float32Array(w * h);
  let strongEdgeCount = 0;
  let darkClusterCount = 0;
  const edgeThreshold = 42;
  const darkThreshold = Math.max(25, meanLuma - Math.max(38, stdLuma * 1.9));

  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx =
        -gray[(y - 1) * w + (x - 1)] +
        gray[(y - 1) * w + (x + 1)] -
        2 * gray[y * w + (x - 1)] +
        2 * gray[y * w + (x + 1)] -
        gray[(y + 1) * w + (x - 1)] +
        gray[(y + 1) * w + (x + 1)];

      const gy =
        -gray[(y - 1) * w + (x - 1)] -
        2 * gray[(y - 1) * w + x] -
        gray[(y - 1) * w + (x + 1)] +
        gray[(y + 1) * w + (x - 1)] +
        2 * gray[(y + 1) * w + x] +
        gray[(y + 1) * w + (x + 1)];

      const grad = Math.sqrt(gx * gx + gy * gy) * 0.25;
      const darkDiff = Math.max(0, meanLuma - gray[i] - 28);

      if (grad > edgeThreshold) strongEdgeCount++;
      if (gray[i] < darkThreshold) darkClusterCount++;

      saliencyRaw[i] = grad * 1.15 + darkDiff * 1.35;
    }
  }

  // Downsample into 28x28 coarse saliency activation grid & compute patch variance
  const cellW = w / SALIENCY_GRID;
  const cellH = h / SALIENCY_GRID;
  const grid = new Float32Array(SALIENCY_GRID * SALIENCY_GRID);
  const cellMeans = new Float32Array(SALIENCY_GRID * SALIENCY_GRID);

  let maxCell = 1e-6;
  for (let gy = 0; gy < SALIENCY_GRID; gy++) {
    for (let gx = 0; gx < SALIENCY_GRID; gx++) {
      const x0 = Math.floor(gx * cellW);
      const y0 = Math.floor(gy * cellH);
      const x1 = Math.min(w, Math.floor((gx + 1) * cellW));
      const y1 = Math.min(h, Math.floor((gy + 1) * cellH));

      let sumSal = 0;
      let sumLum = 0;
      let n = 0;
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const idx = py * w + px;
          sumSal += saliencyRaw[idx];
          sumLum += gray[idx];
          n++;
        }
      }
      const avgSal = sumSal / Math.max(1, n);
      grid[gy * SALIENCY_GRID + gx] = avgSal;
      cellMeans[gy * SALIENCY_GRID + gx] = sumLum / Math.max(1, n);
      if (avgSal > maxCell) maxCell = avgSal;
    }
  }

  // Compute patch contrast variance across cells
  let patchDeviations = 0;
  for (let i = 0; i < cellMeans.length; i++) {
    if (Math.abs(cellMeans[i] - meanLuma) > 22) {
      patchDeviations++;
    }
  }

  // Normalize saliency grid to [0, 1]
  const normalizedGrid = new Float32Array(SALIENCY_GRID * SALIENCY_GRID);
  let peakRaw = 0;
  let avgRaw = 0;
  for (let i = 0; i < grid.length; i++) {
    avgRaw += grid[i];
    if (grid[i] > peakRaw) peakRaw = grid[i];
    normalizedGrid[i] = Math.min(1, grid[i] / Math.max(24, maxCell));
  }
  avgRaw /= grid.length;

  const totalPixels = w * h;
  const edgeAnomalyRatio = Math.min(1, (strongEdgeCount / totalPixels) * 28);
  const darkClusterRatio = Math.min(1, (darkClusterCount / totalPixels) * 32);
  const patchVarianceScore = Math.min(1, (patchDeviations / cellMeans.length) * 6.5);
  const peakSaliency = Math.min(1, Math.max(0, (peakRaw - avgRaw) / 55));

  return {
    features: {
      mean_luminance: Number(meanLuma.toFixed(2)),
      std_luminance: Number(stdLuma.toFixed(2)),
      edge_anomaly_ratio: Number(edgeAnomalyRatio.toFixed(4)),
      dark_cluster_ratio: Number(darkClusterRatio.toFixed(4)),
      patch_variance_score: Number(patchVarianceScore.toFixed(4)),
      peak_saliency: Number(peakSaliency.toFixed(4))
    },
    saliencyGrid: normalizedGrid
  };
}

/**
 * Map a [0, 1] value to an RGB Jet colormap tuple.
 */
function jetColormap(t) {
  const v = Math.max(0, Math.min(1, t));
  const r = clampByte(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 3))));
  const g = clampByte(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 2))));
  const b = clampByte(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 1))));
  return [r, g, b];
}

/**
 * Render a smooth Jet heatmap canvas from the 28x28 saliency grid.
 */
export function renderHeatmapCanvas(saliencyGrid, width = TARGET_SIZE, height = TARGET_SIZE) {
  const smallCanvas = document.createElement("canvas");
  smallCanvas.width = SALIENCY_GRID;
  smallCanvas.height = SALIENCY_GRID;
  const sCtx = smallCanvas.getContext("2d");
  const imgData = sCtx.createImageData(SALIENCY_GRID, SALIENCY_GRID);

  for (let i = 0; i < saliencyGrid.length; i++) {
    const [r, g, b] = jetColormap(saliencyGrid[i]);
    const idx = i * 4;
    imgData.data[idx] = r;
    imgData.data[idx + 1] = g;
    imgData.data[idx + 2] = b;
    imgData.data[idx + 3] = 255;
  }
  sCtx.putImageData(imgData, 0, 0);

  const outCanvas = document.createElement("canvas");
  outCanvas.width = width;
  outCanvas.height = height;
  const oCtx = outCanvas.getContext("2d");
  oCtx.imageSmoothingEnabled = true;
  oCtx.drawImage(smallCanvas, 0, 0, width, height);
  return outCanvas;
}

/**
 * Blend the saliency heatmap over the original part canvas at the specified alpha.
 */
export function renderOverlayCanvas(sourceCanvas, saliencyGrid, alpha = 0.45) {
  const outCanvas = document.createElement("canvas");
  outCanvas.width = sourceCanvas.width;
  outCanvas.height = sourceCanvas.height;
  const ctx = outCanvas.getContext("2d");

  ctx.drawImage(sourceCanvas, 0, 0);
  const heatmap = renderHeatmapCanvas(saliencyGrid, sourceCanvas.width, sourceCanvas.height);

  ctx.globalAlpha = Math.max(0.05, Math.min(0.95, alpha));
  ctx.drawImage(heatmap, 0, 0);
  ctx.globalAlpha = 1.0;

  return outCanvas;
}
