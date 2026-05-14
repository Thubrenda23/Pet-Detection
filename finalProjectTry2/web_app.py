#!/usr/bin/env python3
"""
Small web UI: browser shows your webcam with boxes drawn server-side (MJPEG).
Uses only `weights.pt copy` — same detector as the desktop script.

Run:
  python web_app.py
Then open the URL printed in the terminal (default port 5050).

Note: Port 5000 is often used by macOS "AirPlay Receiver" and can return HTTP 403
instead of your Flask app — we avoid 5000 by default.
"""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import time

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template_string,
    request,
    send_file,
    url_for,
)

from detector import annotate_frame, load_model, process_video_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 35 * 1024 * 1024  # ~35 MB uploads (phone photos)


@app.errorhandler(413)
def _too_large(_e):
    return jsonify({"ok": False, "error": "File is too large. Try an image under ~35 MB."}), 413


_model = None
_pipeline_lock = threading.Lock()
_cap = None

_stats_lock = threading.Lock()
_stats: dict = {
    "cats": 0,
    "dogs": 0,
    "total": 0,
    "conf": 0.70,
    "status": "Waiting for camera…",
    "ts": 0.0,
}


def get_model():
    global _model
    with _pipeline_lock:
        if _model is None:
            _model = load_model()
        return _model


def get_cap():
    """Lazy webcam on device 0."""
    global _cap
    with _pipeline_lock:
        if _cap is None or not _cap.isOpened():
            _cap = cv2.VideoCapture(0)
        return _cap


def _parse_conf(v) -> float:
    try:
        c = float(v)
    except (TypeError, ValueError):
        return 0.70
    return max(0.10, min(1.0, c))


def _decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode uploaded image bytes to BGR. Tries two buffer layouts for OpenCV compatibility."""
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return np.ascontiguousarray(img)
    img2 = cv2.imdecode(np.asarray(bytearray(data), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img2 is None:
        return None
    return np.ascontiguousarray(img2)


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Pet Detection</title>
  <style>
    :root {
      --bg: #0c0e12;
      --surface: #141820;
      --surface-2: #1c2230;
      --border: #2a3344;
      --text: #eef1f6;
      --muted: #8b95a8;
      --accent: #6ea8fe;
      --accent-dim: #4b7fd0;
      --cat: #f0a56e;
      --dog: #9ab0ff;
      --ok: #5ecf9b;
      --radius: 12px;
      --font: "SF Pro Text", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: var(--font);
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .shell {
      max-width: 1200px;
      margin: 0 auto;
      padding: 20px 20px 32px;
    }
    header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 20px;
    }
    header h1 {
      font-size: 1.25rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      margin: 0;
    }
    header p {
      margin: 0;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .layout {
      display: grid;
      grid-template-columns: 1fr minmax(220px, 280px);
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
    }
    .stage {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
    }
    .stage-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }
    .stage-header strong { color: var(--text); font-weight: 600; }
    .video-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 10;
      background: #000;
    }
    .video-wrap img {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    aside {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 0.7rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
    }
    .counts {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .count {
      background: var(--surface-2);
      border-radius: 10px;
      padding: 14px 12px;
      text-align: center;
    }
    .count .n {
      font-size: 2rem;
      font-weight: 700;
      letter-spacing: -0.03em;
      line-height: 1;
    }
    .count.cat .n { color: var(--cat); }
    .count.dog .n { color: var(--dog); }
    .count span.label {
      display: block;
      margin-top: 6px;
      font-size: 0.75rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--surface-2);
      font-size: 0.85rem;
      border: 1px solid var(--border);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
    }
    .dot.live { background: var(--ok); box-shadow: 0 0 0 3px rgba(94, 207, 155, 0.25); }
    .dot.idle { background: #c9a227; }
    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    input[type="range"] {
      flex: 1;
      min-width: 120px;
      accent-color: var(--accent);
      height: 6px;
    }
    .conf-readout {
      font-variant-numeric: tabular-nums;
      font-weight: 600;
      min-width: 3.2rem;
      text-align: right;
      color: var(--accent);
    }
    .slider-meta {
      width: 100%;
      display: flex;
      justify-content: space-between;
      font-size: 0.7rem;
      color: var(--muted);
      margin-top: 6px;
    }
    .uploads {
      margin-top: 22px;
      padding-top: 22px;
      border-top: 1px solid var(--border);
    }
    input[type="file"] {
      font-size: 0.8rem;
      color: var(--muted);
      max-width: 100%;
    }
    button, .btn-file {
      font-family: inherit;
      font-size: 0.85rem;
      font-weight: 500;
      padding: 10px 16px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }
    button:hover, .btn-file:hover {
      background: #252c3d;
      border-color: #3d4a63;
    }
    button.primary {
      background: var(--accent-dim);
      border-color: transparent;
      color: #fff;
    }
    button.primary:hover { background: #5a93e8; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .uploads h3 {
      margin: 0 0 12px;
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    .upload-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .upload-row:last-of-type { margin-bottom: 0; }
    .error-inline {
      display: none;
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 8px;
      background: rgba(220, 80, 80, 0.12);
      border: 1px solid rgba(220, 80, 80, 0.35);
      color: #f5b5b5;
      font-size: 0.85rem;
    }
    .error-inline.visible { display: block; }
    .image-result-panel {
      display: none;
      margin-top: 20px;
      padding: 18px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
    }
    .image-result-panel.visible { display: block; }
    .image-result-panel h4 {
      margin: 0 0 14px;
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }
    .img-result-stats {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }
    .img-stat {
      background: var(--surface-2);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.85rem;
    }
    .img-stat strong { font-variant-numeric: tabular-nums; margin-right: 6px; }
    .img-stat.cat strong { color: var(--cat); }
    .img-stat.dog strong { color: var(--dog); }
    .img-stat.conf strong { color: var(--accent); }
    .image-result-frame {
      width: 100%;
      max-height: min(70vh, 720px);
      background: #000;
      border-radius: 10px;
      overflow: auto;
      border: 1px solid var(--border);
      text-align: center;
    }
    #imagePreview {
      max-width: 100%;
      height: auto;
      vertical-align: middle;
      display: inline-block;
    }
    .hint { font-size: 0.75rem; color: var(--muted); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div>
        <h1>Pet detection</h1>
        <p>YOLO · cats &amp; dogs · custom weights</p>
      </div>
    </header>

    <div class="layout">
      <section class="stage" aria-label="Live detection">
        <div class="stage-header">
          <span>Live camera</span>
          <strong id="feedHint">Loading…</strong>
        </div>
        <div class="video-wrap">
          <img id="stream" src="" alt="Live detection stream"/>
        </div>
      </section>

      <aside>
        <div class="card">
          <h2>Detections</h2>
          <div class="counts">
            <div class="count cat">
              <div class="n" id="catCount">0</div>
              <span class="label">Cats</span>
            </div>
            <div class="count dog">
              <div class="n" id="dogCount">0</div>
              <span class="label">Dogs</span>
            </div>
          </div>
          <p class="hint" style="margin-top:12px;margin-bottom:0;">Total: <span id="totalCount">0</span></p>
        </div>

        <div class="card">
          <h2>Detection status</h2>
          <div class="status-pill" id="statusPill">
            <span class="dot" id="statusDot"></span>
            <span id="statusText">Connecting…</span>
          </div>
        </div>

        <div class="card">
          <h2>Confidence threshold</h2>
          <div class="slider-row">
            <input type="range" id="confSlider" min="0.1" max="1" step="0.01" value="0.70"/>
            <span class="conf-readout" id="confValue">0.70</span>
          </div>
          <div class="slider-meta">
            <span>0.10</span>
            <span>1.00</span>
          </div>
          <p class="hint">Adjust while the stream runs — detections update from the next frames.</p>
        </div>
      </aside>
    </div>

    <section class="uploads">
      <h3>Image detection</h3>
      <p class="hint" style="margin-top:0;margin-bottom:10px;">Runs on your uploaded file using the same model as the live view. Results stay on this page.</p>
      <div class="upload-row">
        <input type="file" id="imageFile" accept="image/*"/>
        <button type="button" class="primary" id="imageBtn">Detect on image</button>
      </div>
      <div id="imageError" class="error-inline" role="alert"></div>

      <div id="imageResultPanel" class="image-result-panel" aria-live="polite">
        <h4>Image result</h4>
        <div class="img-result-stats">
          <span class="img-stat cat"><strong id="imgCats">0</strong> cats</span>
          <span class="img-stat dog"><strong id="imgDogs">0</strong> dogs</span>
          <span class="img-stat"><strong id="imgTotal">0</strong> total</span>
          <span class="img-stat conf"><strong id="imgConf">—</strong> threshold</span>
        </div>
        <div class="image-result-frame">
          <img id="imagePreview" alt="Annotated image with bounding boxes"/>
        </div>
      </div>

      <h3 style="margin-top:22px;">Video file</h3>
      <div class="upload-row">
        <input type="file" id="videoFile" accept="video/*"/>
        <button type="button" id="videoBtn">Process video</button>
      </div>
      <p class="hint">Allow camera access for Python/your IDE under macOS Privacy if the live preview stays black.</p>
    </section>
  </div>

  <script>
    const URLS = {
      feed: {{ video_feed_url | tojson }},
      stats: {{ stats_url | tojson }},
      image: {{ upload_image_url | tojson }},
      video: {{ upload_video_url | tojson }},
    };

    const stream = document.getElementById('stream');
    const slider = document.getElementById('confSlider');
    const confValue = document.getElementById('confValue');
    const catCount = document.getElementById('catCount');
    const dogCount = document.getElementById('dogCount');
    const totalCount = document.getElementById('totalCount');
    const statusText = document.getElementById('statusText');
    const statusDot = document.getElementById('statusDot');
    const feedHint = document.getElementById('feedHint');

    function currentConf() {
      return parseFloat(slider.value);
    }

    function setStreamSrc(conf) {
      const c = Math.max(0.1, Math.min(1, conf));
      stream.src = URLS.feed + '?conf=' + c.toFixed(2) + '&_=' + Date.now();
      feedHint.textContent = 'Threshold ' + c.toFixed(2);
    }

    let streamDebounce = null;
    function scheduleStream(conf) {
      clearTimeout(streamDebounce);
      streamDebounce = setTimeout(() => setStreamSrc(conf), 60);
    }

    slider.addEventListener('input', () => {
      const c = currentConf();
      confValue.textContent = c.toFixed(2);
      scheduleStream(c);
    });

    slider.addEventListener('change', () => {
      const c = currentConf();
      setStreamSrc(c);
    });

    // Initial load
    confValue.textContent = currentConf().toFixed(2);
    setStreamSrc(currentConf());

    async function pollStats() {
      try {
        const r = await fetch(URLS.stats, { cache: 'no-store' });
        const j = await r.json();
        catCount.textContent = j.cats;
        dogCount.textContent = j.dogs;
        totalCount.textContent = j.total;
        const now = Date.now() / 1000;
        if (!j.ts) {
          statusText.textContent = 'Waiting for stream…';
          statusDot.className = 'dot idle';
          return;
        }
        const fresh = (now - j.ts) < 4;
        statusText.textContent = j.status || '—';
        statusDot.className = 'dot' + (fresh ? ' live' : ' idle');
        if (!fresh) {
          statusText.textContent = 'Stream reconnecting…';
        }
      } catch (e) {
        statusText.textContent = 'Stats unavailable';
        statusDot.className = 'dot idle';
      }
    }
    setInterval(pollStats, 220);
    pollStats();

    function showImageError(msg) {
      const el = document.getElementById('imageError');
      el.textContent = msg || '';
      el.classList.toggle('visible', !!msg);
    }

    function hideImageError() { showImageError(''); }

    document.getElementById('imageBtn').addEventListener('click', async () => {
      hideImageError();
      const btn = document.getElementById('imageBtn');
      const fileInput = document.getElementById('imageFile');
      const file = fileInput.files && fileInput.files[0];
      if (!file) {
        showImageError('Choose an image file first.');
        return;
      }
      const fd = new FormData();
      fd.append('file', file, file.name);
      fd.append('conf', currentConf().toFixed(2));
      btn.disabled = true;
      btn.textContent = 'Detecting…';
      try {
        const res = await fetch(URLS.image, {
          method: 'POST',
          body: fd,
          headers: { Accept: 'application/json' },
        });
        let j = null;
        try {
          j = await res.json();
        } catch (_) {
          showImageError('Server returned a non-JSON response (status ' + res.status + ').');
          return;
        }
        if (!res.ok || !j.ok) {
          showImageError(j.error || ('Request failed (' + res.status + ').'));
          return;
        }
        if (!j.png_base64) {
          showImageError('Missing image data in response.');
          return;
        }
        document.getElementById('imgCats').textContent = String(j.cats);
        document.getElementById('imgDogs').textContent = String(j.dogs);
        document.getElementById('imgTotal').textContent = String(j.total);
        document.getElementById('imgConf').textContent = Number(j.conf).toFixed(2);
        const prev = document.getElementById('imagePreview');
        prev.src = 'data:image/png;base64,' + j.png_base64;
        document.getElementById('imageResultPanel').classList.add('visible');
      } catch (err) {
        showImageError('Network error: ' + (err && err.message ? err.message : 'could not reach server'));
      } finally {
        btn.disabled = false;
        btn.textContent = 'Detect on image';
      }
    });

    document.getElementById('videoBtn').addEventListener('click', async () => {
      const btn = document.getElementById('videoBtn');
      const file = document.getElementById('videoFile').files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('file', file, file.name);
      fd.append('conf', currentConf().toFixed(2));
      btn.disabled = true;
      btn.textContent = 'Processing…';
      try {
        const res = await fetch(URLS.video, { method: 'POST', body: fd });
        const ct = (res.headers.get('content-type') || '').toLowerCase();
        if (!res.ok) {
          let msg = 'Video processing failed.';
          try {
            if (ct.includes('application/json')) {
              const j = await res.json();
              if (j.error) msg = j.error;
            }
          } catch (_) {}
          alert(msg);
          return;
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'annotated_pets.mp4';
        a.click();
        URL.revokeObjectURL(url);
      } catch (err) {
        alert('Video processing failed or was cancelled.');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Process video';
      }
    });
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        PAGE,
        video_feed_url=url_for("video_feed"),
        stats_url=url_for("api_stats"),
        upload_image_url=url_for("upload_image"),
        upload_video_url=url_for("upload_video"),
    )


@app.route("/api/stats")
def api_stats():
    with _stats_lock:
        return jsonify(dict(_stats))


def mjpeg_stream(conf: float):
    boundary = b"frame"
    get_model()
    get_cap()

    while True:
        with _pipeline_lock:
            cap = _cap
            model = _model
            if cap is None or model is None:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            annotated, stats = annotate_frame(model, frame, conf, draw_overlay=False)
            ok_j, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            total = int(stats["cat_count"]) + int(stats["dog_count"])
            st_msg = (
                f"{total} pet(s) · conf {conf:.2f}"
                if total
                else f"No pets above threshold · conf {conf:.2f}"
            )
            with _stats_lock:
                _stats["cats"] = int(stats["cat_count"])
                _stats["dogs"] = int(stats["dog_count"])
                _stats["total"] = total
                _stats["conf"] = float(conf)
                _stats["status"] = st_msg
                _stats["ts"] = time.time()
        if not ok_j:
            continue
        chunk = (
            b"--" + boundary + b"\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        )
        yield chunk


@app.route("/video_feed")
def video_feed():
    conf = _parse_conf(request.args.get("conf", "0.70"))
    return Response(
        mjpeg_stream(conf),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/upload_image", methods=["POST"])
def upload_image():
    conf = _parse_conf(request.form.get("conf"))
    f = request.files.get("file")
    if not f or not getattr(f, "filename", None):
        return jsonify({"ok": False, "error": "No file uploaded."}), 400
    data = f.read()
    if not data:
        return jsonify({"ok": False, "error": "Empty file."}), 400
    arr = _decode_image_bytes(data)
    if arr is None:
        return jsonify(
            {
                "ok": False,
                "error": "Could not decode image. Use a standard JPEG or PNG.",
            }
        ), 400
    try:
        model = get_model()
        # Same YOLO model as the live stream — serialize inference.
        with _pipeline_lock:
            annotated, stats = annotate_frame(model, arr, conf, draw_overlay=True)
        ok, enc = cv2.imencode(".png", annotated)
        if not ok:
            return jsonify(
                {"ok": False, "error": "Could not encode the result image."}
            ), 500
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")
        cats = int(stats["cat_count"])
        dogs = int(stats["dog_count"])
        return jsonify(
            {
                "ok": True,
                "png_base64": b64,
                "cats": cats,
                "dogs": dogs,
                "total": cats + dogs,
                "conf": float(stats["conf"]),
            }
        )
    except Exception as exc:
        return jsonify(
            {"ok": False, "error": str(exc) or "Detection failed on the server."}
        ), 500


@app.route("/upload_video", methods=["POST"])
def upload_video():
    conf = _parse_conf(request.form.get("conf"))
    f = request.files.get("file")
    if not f or not getattr(f, "filename", None):
        return jsonify({"ok": False, "error": "No file uploaded."}), 400
    try:
        model = get_model()
        suffix = os.path.splitext(f.filename or "")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(f.read())
            in_path = tmp_in.name
        out_path = in_path + "_annotated.mp4"
        try:
            with _pipeline_lock:
                process_video_file(model, in_path, conf, out_path)
            return send_file(out_path, as_attachment=True, download_name="annotated_pets.mp4")
        finally:
            try:
                os.remove(in_path)
            except OSError:
                pass
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc) or "Video processing failed."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"\n  Open in your browser: http://{host}:{port}\n")
    app.run(host=host, port=port, threaded=True)
