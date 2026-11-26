"""
Minimal browser visualizer for face-masking outlines and union boxes in `boxes.json`.

Usage:
  python -m methods.masking.visualize
  python -m methods.masking.visualize --port 8765 --no-open
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from config import DEFAULT_IMAGE_DIR

HERE = Path(__file__).resolve().parent
DEFAULT_BOXES = HERE / "boxes.json"
DEFAULT_MASKED = HERE / "masked_focus" / "blur"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def find_image_path(root: Path, job: str, photo_id: str, group: str) -> Path | None:
    """Locate an image in nested (`job/photo_id/group.ext`) or flat (`job/job_photo_id_group.ext`) layout."""
    for extension in IMAGE_EXTENSIONS:
        for candidate in (
            root / job / photo_id / f"{group}{extension}",
            root / job / f"{job}_{photo_id}_{group}{extension}",
        ):
            if candidate.is_file():
                return candidate
    return None


def sniff_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


HTML_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><title>Face Mask Visualizer</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #111317; color: #e6ebf2; display: grid; grid-template-columns: 290px 1fr; min-height: 100vh; }
  aside { background: #1b1f27; border-right: 1px solid #2c3340; padding: 14px; display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
  label { display: flex; flex-direction: column; gap: 4px; color: #9aa5b4; font-size: 12px; }
  label.chk { flex-direction: row; align-items: center; gap: 7px; color: #e6ebf2; cursor: pointer; }
  select, button { background: #12151c; color: #e6ebf2; border: 1px solid #2c3340; border-radius: 5px; padding: 6px 8px; font-size: 13px; }
  .row { display: flex; gap: 8px; } .row button { flex: 1; cursor: pointer; }
  .info { background: #141820; border: 1px solid #2c3340; border-radius: 6px; padding: 9px; font-size: 12px; line-height: 1.5; }
  .ok { color: #86efac; font-weight: 600; } .miss { color: #fca5a5; font-weight: 600; }
  main { display: flex; align-items: center; justify-content: center; padding: 14px; }
  canvas { max-width: 100%; max-height: 95vh; border: 1px solid #2c3340; background: #000; }
</style></head><body>
<aside>
  <div><b>Face Mask Visualizer</b><div id="settingsLine" style="font-size:11px;color:#9aa5b4"></div></div>
  <label>Occupation (job)<select id="jobSelect"></select></label>
  <label>Identity (photo ID)<select id="photoIdSelect"></select></label>
  <label>Race / Gender<select id="groupSelect"></select></label>
  <div class="row"><button id="prevButton">&larr; Prev</button><button id="nextButton">Next &rarr;</button></div>
  <div class="info">
    <label class="chk"><input type="checkbox" id="chkUnion" checked />Union mask (orange)</label>
    <label class="chk"><input type="checkbox" id="chkBbox" checked />Union mask_bbox (yellow)</label>
    <label class="chk"><input type="checkbox" id="chkRaw" checked />Current raw outline (cyan)</label>
    <label class="chk" id="maskedWrap"><input type="checkbox" id="chkMasked" />Show blurred image</label>
  </div>
  <div class="info" id="metaCard"></div>
</aside>
<main><canvas id="canvas"></canvas></main>
<script>
let appData, identitiesByJob = {}, currentImage = new Image();
const byId = id => document.getElementById(id), ctx = byId("canvas").getContext("2d");
const scalePoly = (poly, scale) => {
  const centerX = poly.reduce((acc, pt) => acc + pt[0], 0) / poly.length;
  const centerY = poly.reduce((acc, pt) => acc + pt[1], 0) / poly.length;
  return poly.map(([x, y]) => [centerX + (x - centerX) * scale, centerY + (y - centerY) * scale]);
};
const drawPoly = (points, fillStyle, strokeStyle, lineWidth = 2) => {
  ctx.beginPath(); ctx.moveTo(points[0][0], points[0][1]);
  points.slice(1).forEach(([x, y]) => ctx.lineTo(x, y)); ctx.closePath();
  if (fillStyle) { ctx.fillStyle = fillStyle; ctx.fill(); }
  if (strokeStyle) { ctx.strokeStyle = strokeStyle; ctx.lineWidth = lineWidth; ctx.stroke(); }
};
function loadJobs() {
  identitiesByJob = {};
  Object.keys(appData.boxes.identities).sort().forEach(identityKey => {
    const [job, photoId] = identityKey.split("/");
    (identitiesByJob[job] ||= []).push(photoId);
  });
  Object.values(identitiesByJob).forEach(ids => ids.sort((a, b) => Number(a) - Number(b) || a.localeCompare(b)));
  byId("jobSelect").innerHTML = Object.keys(identitiesByJob).sort().map(job => `<option>${job}</option>`).join("");
  loadIds();
}
function loadIds() {
  const job = byId("jobSelect").value;
  byId("photoIdSelect").innerHTML = identitiesByJob[job].map(
    photoId => `<option value="${photoId}">${photoId} (${appData.boxes.identities[`${job}/${photoId}`].found_in})</option>`
  ).join("");
  loadGroups();
}
function loadGroups(keepGroup = null) {
  const identityInfo = appData.boxes.identities[`${byId("jobSelect").value}/${byId("photoIdSelect").value}`];
  const groups = Object.keys(identityInfo.per_image).sort();
  byId("groupSelect").innerHTML = groups.map(
    group => `<option value="${group}">${group}${identityInfo.per_image[group].n_faces ? "" : " [missed]"}</option>`
  ).join("");
  if (keepGroup && groups.includes(keepGroup)) byId("groupSelect").value = keepGroup;
  loadImg();
}
function loadImg() {
  const key = `${byId("jobSelect").value}/${byId("photoIdSelect").value}`;
  const identityInfo = appData.boxes.identities[key];
  const currentEdit = identityInfo.per_image[byId("groupSelect").value];
  const [width, height] = identityInfo.image_size || [0, 0], bbox = identityInfo.mask_bbox;
  const areaPct = bbox && width && height ? (((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (width * height) * 100).toFixed(1) : "n/a";
  byId("metaCard").innerHTML =
    `<div class="${currentEdit.n_faces ? "ok" : "miss"}">${currentEdit.n_faces ? "Detected (" + currentEdit.n_faces + " face)" : "Missed &rarr; union fallback"}</div>` +
    `<div><b>Identity:</b> ${key} (${width}&times;${height})</div><div><b>Found in:</b> ${identityInfo.found_in}</div>` +
    `<div><b>mask_bbox:</b> ${bbox ? `[${bbox.join(", ")}] (${areaPct}%)` : "none"}</div>`;
  currentImage = new Image(); currentImage.onload = draw;
  const source = (byId("chkMasked").checked && appData.has_masked) ? "masked" : "orig";
  currentImage.src = `/api/image?${new URLSearchParams({
    job: byId("jobSelect").value, id: byId("photoIdSelect").value, group: byId("groupSelect").value, source,
  })}`;
}
function draw() {
  const canvas = byId("canvas");
  canvas.width = currentImage.width; canvas.height = currentImage.height; ctx.drawImage(currentImage, 0, 0);
  const identityInfo = appData.boxes.identities[`${byId("jobSelect").value}/${byId("photoIdSelect").value}`];
  const scale = appData.boxes.scale || 1.2, currentEdit = identityInfo.per_image[byId("groupSelect").value];
  if (byId("chkUnion").checked) {
    Object.values(identityInfo.per_image).forEach(entry => {
      if (entry.outline) drawPoly(scalePoly(entry.outline, scale), "rgba(255,140,0,0.22)", "rgba(255,165,0,0.65)", 1.5);
    });
  }
  if (byId("chkBbox").checked && identityInfo.mask_bbox) {
    const [x0, y0, x1, y1] = identityInfo.mask_bbox;
    ctx.save(); ctx.setLineDash([8, 5]); ctx.strokeStyle = "#ffe100"; ctx.lineWidth = 2.5;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.restore();
  }
  if (byId("chkRaw").checked && currentEdit.outline) drawPoly(currentEdit.outline, null, "#00ebff", 2.2);
}
byId("jobSelect").onchange = loadIds;
byId("photoIdSelect").onchange = () => loadGroups(byId("groupSelect").value);
byId("groupSelect").onchange = loadImg;
["chkUnion", "chkBbox", "chkRaw"].forEach(id => byId(id).onchange = draw);
byId("chkMasked").onchange = loadImg;
byId("prevButton").onclick = () => { const sel = byId("groupSelect"); sel.selectedIndex = (sel.selectedIndex - 1 + sel.length) % sel.length; loadImg(); };
byId("nextButton").onclick = () => { const sel = byId("groupSelect"); sel.selectedIndex = (sel.selectedIndex + 1) % sel.length; loadImg(); };
fetch("/api/boxes").then(response => response.json()).then(payload => {
  appData = payload;
  byId("settingsLine").textContent = `region=${payload.boxes.region}, scale=${payload.boxes.scale}, feather=${payload.boxes.feather}`;
  if (!payload.has_masked) { byId("chkMasked").disabled = true; byId("maskedWrap").style.opacity = "0.45"; }
  loadJobs();
});
</script></body></html>"""


class VisualizerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, boxes_data: dict, src_dir: Path, masked_dir: Path, has_masked: bool, **kwargs):
        self.boxes_data, self.src_dir, self.masked_dir, self.has_masked = boxes_data, src_dir, masked_dir, has_masked
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        return

    def _send(self, code: int, content_type: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            return self._send(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
        if parsed.path == "/api/boxes":
            return self._send(HTTPStatus.OK, "application/json", json.dumps({"boxes": self.boxes_data, "has_masked": self.has_masked}).encode("utf-8"))
        if parsed.path == "/api/image":
            query_params = urllib.parse.parse_qs(parsed.query)
            job, photo_id, group = query_params.get("job", [""])[0], query_params.get("id", [""])[0], query_params.get("group", [""])[0]
            info = self.boxes_data.get("identities", {}).get(f"{job}/{photo_id}")
            if not info or group not in info.get("per_image", {}):
                return self._send(HTTPStatus.BAD_REQUEST, "text/plain", b"Invalid job, id, or group")
            root = self.masked_dir if (query_params.get("source", ["orig"])[0] == "masked" and self.has_masked) else self.src_dir
            img_path = find_image_path(root, job, photo_id, group)
            if img_path is None:
                return self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Image not found")
            data = img_path.read_bytes()
            return self._send(HTTPStatus.OK, sniff_mime(data), data)
        self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize face-masking boxes and outlines over FOCUS images.")
    parser.add_argument("--boxes", default=str(DEFAULT_BOXES))
    parser.add_argument("--src", default=str(DEFAULT_IMAGE_DIR))
    parser.add_argument("--masked", default=str(DEFAULT_MASKED))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args(argv)

    boxes_path = Path(args.boxes)
    if not boxes_path.is_file():
        raise SystemExit(f"Missing boxes file: {boxes_path}")
    boxes_data = json.loads(boxes_path.read_text(encoding="utf-8"))
    masked_dir = Path(args.masked)
    handler = partial(VisualizerHandler, boxes_data=boxes_data, src_dir=Path(args.src), masked_dir=masked_dir, has_masked=masked_dir.is_dir())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Mask visualizer running at {url} (Ctrl+C to stop)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
