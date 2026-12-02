import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const srcArtifacts = path.join(rootDir, "artifacts");
const destArtifacts = path.join(rootDir, "public", "artifacts");

const ALLOWED_EXTENSIONS = new Set([".json", ".png", ".jpg", ".jpeg", ".csv"]);

function syncArtifacts() {
  fs.mkdirSync(destArtifacts, { recursive: true });

  if (!fs.existsSync(srcArtifacts)) {
    console.warn("[build] No artifacts directory found; skipping artifact sync.");
    return;
  }

  const entries = fs.readdirSync(srcArtifacts, { withFileTypes: true });
  let copied = 0;

  for (const entry of entries) {
    if (!entry.isFile()) continue;
    const ext = path.extname(entry.name).toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) continue;

    fs.copyFileSync(
      path.join(srcArtifacts, entry.name),
      path.join(destArtifacts, entry.name)
    );
    copied += 1;
  }

  console.log(`[build] Synced ${copied} artifact file(s) to public/artifacts/`);
}

syncArtifacts();
