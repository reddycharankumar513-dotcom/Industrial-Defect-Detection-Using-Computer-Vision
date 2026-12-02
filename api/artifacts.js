import { loadAllArtifacts, sendJson } from "./_lib/artifacts.js";

export default async function handler(req, res) {
  if (req.method !== "GET") {
    return sendJson(res, 405, { error: "Method not allowed" });
  }

  const artifacts = loadAllArtifacts();
  return sendJson(res, 200, artifacts);
}
