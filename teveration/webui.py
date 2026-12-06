"""A web page for the model, served from this machine. The model is loaded once and stays loaded.

    python -m teveration webui [--port 7860] [--host 127.0.0.1]

Only the standard library, NumPy and Pillow are used. The page talks to three calls: POST /api/t2i, /api/i2i, /api/dense.

Nothing is kept. The server writes no log and no file: prompts and pictures exist in memory only for the length of a
request, and the one line it prints is its address. The page stores nothing in the browser (no cookies, no local storage,
responses are marked no-store), so results are gone when the tab is closed, unless you saved them with "Save".
"""
import base64
import io
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from .engine import I2I_TASKS, NYU13, VERSION

PALETTE = np.array([[230, 159, 0], [204, 121, 167], [240, 228, 186], [213, 94, 0], [166, 118, 82], [86, 180, 233], [0, 158, 115],
                    [240, 200, 60], [180, 70, 110], [120, 90, 200], [40, 40, 40], [200, 205, 215], [110, 200, 230]], dtype=np.float32)
TASK_NAMES = {"hed": "Edge map to image", "depth": "Depth map to image", "colorize": "Colorize a grey photo", "anime": "Anime style",
              "ghibli": "Ghibli style", "watercolor": "Watercolor style"}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teveration 2</title>
<style>
:root { --bg:#f6f5f2; --panel:#fff; --ink:#1d1d1f; --soft:#6b6b70; --line:#dedcd6; --accent:#c2410c; --accent-ink:#fff; }
@media (prefers-color-scheme: dark) { :root { --bg:#141416; --panel:#1e1e21; --ink:#ececee; --soft:#9a9aa2; --line:#303035; --accent:#f97316; --accent-ink:#141416; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, "Segoe UI", sans-serif; }
header { display:flex; align-items:baseline; gap:14px; padding:18px 24px 6px; flex-wrap:wrap; }
h1 { font-size:20px; margin:0; letter-spacing:.2px; }
#status { color:var(--soft); font-size:13px; }
nav { display:flex; gap:4px; padding:10px 24px 0; border-bottom:1px solid var(--line); }
nav button { background:none; border:0; border-bottom:2px solid transparent; color:var(--soft); padding:9px 14px; font:inherit; cursor:pointer; }
nav button.on { color:var(--ink); border-bottom-color:var(--accent); font-weight:600; }
main { display:grid; grid-template-columns:minmax(280px, 380px) 1fr; gap:22px; padding:22px 24px 40px; max-width:1500px; }
@media (max-width: 820px) { main { grid-template-columns:1fr; } }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px; align-self:start; }
label { display:block; font-size:13px; color:var(--soft); margin:12px 0 5px; }
label:first-child { margin-top:0; }
textarea, input[type=text], input[type=number], select { width:100%; background:var(--bg); color:var(--ink); border:1px solid var(--line);
  border-radius:7px; padding:9px 10px; font:inherit; }
textarea { min-height:96px; resize:vertical; }
.row { display:flex; gap:10px; } .row > div { flex:1; }
.go { margin-top:16px; width:100%; background:var(--accent); color:var(--accent-ink); border:0; border-radius:7px; padding:11px; font:inherit;
  font-weight:600; cursor:pointer; }
.go:disabled { opacity:.55; cursor:progress; }
.drop { border:1.5px dashed var(--line); border-radius:8px; padding:14px; text-align:center; color:var(--soft); cursor:pointer; }
.drop.over { border-color:var(--accent); color:var(--ink); }
.drop img { max-width:100%; max-height:220px; border-radius:6px; display:block; margin:0 auto 6px; }
.hint { font-size:12.5px; color:var(--soft); margin-top:10px; }
#out { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:14px; align-content:start; }
figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
figure img { width:100%; display:block; background:#0002; }
figcaption { display:flex; justify-content:space-between; gap:8px; padding:8px 10px; font-size:12.5px; color:var(--soft); }
figcaption a { color:var(--accent); text-decoration:none; }
#empty { color:var(--soft); padding:30px 4px; }
#msg { color:var(--soft); font-size:13px; margin-top:10px; min-height:18px; } #msg.err { color:#dc2626; }
[hidden] { display:none !important; }
</style></head><body>
<header><h1>Teveration 2</h1><span id="status">loading…</span></header>
<nav><button data-tab="t2i" class="on">Text to image</button><button data-tab="i2i">Image to image</button><button data-tab="dense">Segmentation, depth, normals</button></nav>
<main>
 <section class="panel">
  <div id="tab-t2i">
   <label for="prompt">Prompt (English)</label><textarea id="prompt">A lighthouse on a rocky cliff under a stormy sky.</textarea>
   <div class="row"><div><label for="n">Pictures</label><select id="n"><option>1</option><option>2</option><option selected>4</option><option>8</option></select></div>
   <div><label for="seed">Seed (empty = random)</label><input id="seed" type="number" min="0" placeholder="random"></div></div>
  </div>
  <div id="tab-i2i" hidden>
   <label>Picture</label><div class="drop" data-for="i2i"><span>Click, drop or paste a picture</span></div>
   <label for="task">What to do</label><select id="task"></select>
   <label for="caption">Caption (for edge map and depth map: what the picture shows)</label><input id="caption" type="text" placeholder="optional">
   <label for="seed2">Seed (empty = random)</label><input id="seed2" type="number" min="0" placeholder="random">
  </div>
  <div id="tab-dense" hidden>
   <label>Picture</label><div class="drop" data-for="dense"><span>Click, drop or paste a picture</span></div>
   <p class="hint">Returns three maps: 13 indoor classes, depth in meters, surface normals. It was trained on indoor rooms, so outdoor pictures give rough maps.</p>
  </div>
  <button class="go" id="go">Generate</button><div id="msg"></div>
  <input type="file" id="file" accept="image/*" hidden>
 </section>
 <section><div id="empty">Results appear here. Pictures are 512 × 512. Nothing is saved or logged: prompts and pictures exist only in this tab and are gone when you close it, unless you press Save.</div><div id="out"></div></section>
</main>
<script>
const $ = id => document.getElementById(id);
let tab = "t2i"; const pics = {i2i: null, dense: null}; let target = null;
fetch("/api/info").then(r => r.json()).then(i => {
  $("status").textContent = `${i.quality} model · running on ${i.backend} · loaded in ${i.load_s.toFixed(1)} s · stays loaded while this page's server runs`;
  for (const [k, v] of Object.entries(i.tasks)) $("task").add(new Option(v, k));
  $("task").value = "ghibli";
});
document.querySelectorAll("nav button").forEach(b => b.onclick = () => {
  tab = b.dataset.tab;
  document.querySelectorAll("nav button").forEach(x => x.classList.toggle("on", x === b));
  for (const t of ["t2i", "i2i", "dense"]) $("tab-" + t).hidden = t !== tab;
  $("go").textContent = tab === "dense" ? "Predict" : "Generate";
});
function setPic(which, file) {
  if (!file || !file.type.startsWith("image/")) return;
  const r = new FileReader();
  r.onload = () => { pics[which] = r.result; const d = document.querySelector(`.drop[data-for=${which}]`); d.innerHTML = `<img src="${r.result}" alt="your picture"><span>Click to change</span>`; };
  r.readAsDataURL(file);
}
document.querySelectorAll(".drop").forEach(d => {
  d.onclick = () => { target = d.dataset.for; $("file").click(); };
  d.ondragover = e => { e.preventDefault(); d.classList.add("over"); };
  d.ondragleave = () => d.classList.remove("over");
  d.ondrop = e => { e.preventDefault(); d.classList.remove("over"); setPic(d.dataset.for, e.dataTransfer.files[0]); };
});
$("file").onchange = e => { setPic(target, e.target.files[0]); e.target.value = ""; };
document.onpaste = e => { const f = [...e.clipboardData.files][0]; if (f && tab !== "t2i") setPic(tab, f); };
function say(text, err) { $("msg").textContent = text; $("msg").className = err ? "err" : ""; }
function show(items) {
  $("empty").hidden = true;
  for (const it of items.reverse()) {
    const f = document.createElement("figure"), src = "data:image/png;base64," + it.png;
    f.innerHTML = `<img src="${src}" alt=""><figcaption><span></span><a download="${it.file}" href="${src}">Save</a></figcaption>`;
    f.querySelector("img").alt = it.label; f.querySelector("span").textContent = it.label;
    $("out").prepend(f);
  }
}
$("go").onclick = async () => {
  let body;
  if (tab === "t2i") body = {prompt: $("prompt").value.trim(), n: +$("n").value, seed: $("seed").value === "" ? null : +$("seed").value};
  else if (tab === "i2i") body = {image: pics.i2i, task: $("task").value, caption: $("caption").value, seed: $("seed2").value === "" ? null : +$("seed2").value};
  else body = {image: pics.dense};
  if (tab === "t2i" && !body.prompt) return say("Write a prompt first.", true);
  if (tab !== "t2i" && !body.image) return say("Choose a picture first.", true);
  $("go").disabled = true; say("Working…");
  try {
    const r = await fetch("/api/" + tab, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    show(j.items); say(`${j.items.length} picture${j.items.length > 1 ? "s" : ""} in ${j.seconds.toFixed(2)} s`);
  } catch (e) { say(e.message, true); }
  $("go").disabled = false;
};
$("prompt").onkeydown = e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("go").click(); };
</script></body></html>
"""


def _png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _picture(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if max(im.size) > 2048:                                  # nothing is gained from more, the model works at 512
        im.thumbnail((2048, 2048))
    return np.asarray(im)


def _dense_views(r, pic):
    seg = (0.85 * PALETTE[r["seg"][0]] + 0.15 * pic).astype(np.uint8)
    d = r["depth"][0]
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    depth = (255 * (1 - np.clip((d - lo) / max(float(hi - lo), 1e-3), 0, 1))).astype(np.uint8)
    normal = ((r["normal"][0] + 1) * 127.5).clip(0, 255).astype(np.uint8)
    return seg, np.stack([depth] * 3, -1), normal


def quiet(streams=(1, 2)):
    """send the process's output (the engine's included) to nowhere"""
    import os
    import sys
    null = os.open(os.devnull, os.O_WRONLY)
    for fd in streams:
        try:
            (sys.stdout, sys.stderr)[fd - 1].flush()
            os.dup2(null, fd)
        except (OSError, ValueError):
            pass


def serve(tev, host="127.0.0.1", port=7860, load_s=0.0):
    lock = threading.Lock()                                  # the engine answers one request at a time

    def t2i(q):
        prompt, n = str(q["prompt"]).strip(), max(1, min(int(q.get("n", 1)), 8))
        seed = random.randrange(2 ** 31 - 8) if q.get("seed") is None else int(q["seed"])
        images = tev.text_to_image([prompt] * n, seed=seed)
        return [{"png": _png(im), "label": f"seed {seed + i} · {prompt[:60]}", "file": f"teveration_{seed + i}.png"} for i, im in enumerate(images)]

    def i2i(q):
        task = q["task"]
        if task not in I2I_TASKS:
            raise ValueError(f"task must be one of {I2I_TASKS}")
        seed = random.randrange(2 ** 31 - 8) if q.get("seed") is None else int(q["seed"])
        out = tev.image_to_image([_picture(q["image"])], task, captions=str(q.get("caption") or ""), seed=seed)
        return [{"png": _png(out[0]), "label": f"{TASK_NAMES[task]} · seed {seed}", "file": f"teveration_{task}_{seed}.png"}]

    def dense(q):
        pic = np.asarray(Image.fromarray(_picture(q["image"])).resize((512, 512), Image.BICUBIC))
        seg, depth, normal = _dense_views(tev.dense_predict([pic]), pic)
        classes = ", ".join(NYU13)
        return [{"png": _png(seg), "label": f"Segmentation ({classes})", "file": "teveration_seg.png"},
                {"png": _png(depth), "label": "Depth (bright = near)", "file": "teveration_depth.png"},
                {"png": _png(normal), "label": "Surface normals", "file": "teveration_normals.png"}]

    calls = {"/api/t2i": t2i, "/api/i2i": i2i, "/api/dense": dense}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send(200, {"version": VERSION, "quality": tev.quality, "backend": tev.backend, "load_s": load_s, "vision": tev.vision,
                                 "tasks": {t: TASK_NAMES[t] for t in I2I_TASKS}})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            fn = calls.get(self.path)
            if fn is None:
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 64 << 20:
                    return self._send(413, {"error": "the picture is too large"})
                q = json.loads(self.rfile.read(n) or b"{}")
                t0 = time.time()
                with lock:
                    items = fn(q)
                self._send(200, {"items": items, "seconds": time.time() - t0})
            except Exception as e:  # noqa: BLE001
                self._send(400, {"error": str(e)[:300]})

        def log_message(self, *args):
            pass

    class Quiet(ThreadingHTTPServer):
        def handle_error(self, request, client_address):     # no traceback of a dropped connection either
            pass

    httpd = Quiet((host, port), Handler)
    print(f"teveration: web page on http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}  (Ctrl+C stops it and frees the GPU)", flush=True)
    quiet()                                                  # from here on the process prints nothing
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        tev.close()
