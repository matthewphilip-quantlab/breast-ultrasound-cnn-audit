"""Local page for filling pair_review.csv, one pair per screen.

Uses only the standard library and listens on 127.0.0.1. The browser receives
pair IDs, answers and pixels. Image IDs, file names, labels and similarity
scores stay on the server. By default only the pairs in pair_audit.csv are
shown, in the order of that file. The page does not say why a pair was chosen.

Run from the repository root: python3 -m src.data.review_pairs
"""

import argparse
import csv
import errno
import hashlib
import json
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["pair_id", "decision", "note"]
CHOICES = {
    "copy": ("same", "copy"),
    "lesion": ("same", "lesion"),
    "unsure": ("same", "unsure"),
    "different": ("different", ""),
}

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Pair review</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column;
         background: #16181b; color: #e8e8e8; font: 16px system-ui, sans-serif; }
  header, footer { display: flex; align-items: center; gap: 12px; padding: 10px 16px; }
  #pair { font-size: 22px; font-weight: 600; }
  #answer { color: #ffd479; }
  #progress { margin-left: auto; }
  #bar { height: 4px; background: #33373d; }
  #fill { height: 100%; width: 0; background: #6fb1ff; }
  main { flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 10px;
         padding: 10px; }
  main img { width: 100%; height: 100%; min-height: 0; object-fit: contain; background: #000; }
  main.loading img { visibility: hidden; }
  button { font: inherit; color: inherit; background: #2a2e34; border: 1px solid #4a5058;
           border-radius: 6px; padding: 8px 14px; cursor: pointer; }
  button:hover { background: #383d45; }
  button.current { border-color: #ffd479; }
  #error { color: #ff8f8f; margin-left: auto; }
</style>
</head>
<body>
<header><span id="pair"></span><span id="answer"></span><span id="progress"></span></header>
<div id="bar"><div id="fill"></div></div>
<main id="images"><img id="left" alt="left image"><img id="right" alt="right image"></main>
<footer>
  <button data-move="-1">&larr; Back</button>
  <button data-choice="copy">C &middot; same / copy</button>
  <button data-choice="lesion">L &middot; same / lesion</button>
  <button data-choice="unsure">U &middot; same / unsure</button>
  <button data-choice="different">D &middot; different</button>
  <button data-move="1">Next &rarr;</button>
  <span id="error" role="alert"></span>
</footer>
<script>
const KEYS = {c: "copy", l: "lesion", u: "unsure", d: "different"};
const el = id => document.getElementById(id);
let pairs = [], index = 0, busy = true;

const answered = p => p.decision !== "";
const label = p => answered(p) ? p.decision + (p.note ? " / " + p.note : "") : "";

function nextOpen(from) {
  const after = pairs.findIndex((p, i) => i > from && !answered(p));
  return after >= 0 ? after : pairs.findIndex(p => !answered(p));
}

function load(img, src) {
  return new Promise((ok, fail) => {
    img.onload = ok;
    img.onerror = () => fail(new Error("Image could not be loaded"));
    img.src = src;
  });
}

async function show(i) {
  busy = true;
  index = i;
  const p = pairs[i], done = pairs.filter(answered).length;
  el("pair").textContent = p.pair_id;
  el("answer").textContent = answered(p) ? "Saved: " + label(p) : "";
  el("progress").textContent = done === pairs.length
    ? `All ${pairs.length} pairs answered. You can close this page.`
    : `${done} of ${pairs.length} answered`;
  el("fill").style.width = 100 * done / pairs.length + "%";
  for (const b of document.querySelectorAll("[data-choice]")) {
    const kind = p.decision === "different" ? "different" : p.note;
    b.classList.toggle("current", answered(p) && b.dataset.choice === kind);
  }
  el("images").classList.add("loading");
  try {
    await Promise.all(["left", "right"].map(s => load(el(s), `/image/${p.pair_id}/${s}`)));
    el("images").classList.remove("loading");
    busy = false;
  } catch (e) { el("error").textContent = e.message; }
}

function move(step) {
  const target = index + step;
  if (!busy && target >= 0 && target < pairs.length) show(target);
}

async function choose(choice) {
  if (busy) return;
  busy = true;
  el("error").textContent = "";
  try {
    const r = await fetch("/api/answer", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({pair_id: pairs[index].pair_id, choice}),
    });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error);
    pairs[index] = body;
    const next = nextOpen(index);
    await show(next >= 0 ? next : index);
  } catch (e) {
    el("error").textContent = "NOT SAVED: " + e.message;
    busy = false;
  }
}

document.addEventListener("keydown", e => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  const choice = KEYS[e.key.toLowerCase()];
  if (choice) choose(choice);
  else if (e.key === "ArrowLeft") move(-1);
  else if (e.key === "ArrowRight") move(1);
});
document.querySelector("footer").addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  b.blur();
  if (b.dataset.choice) choose(b.dataset.choice);
  else move(Number(b.dataset.move));
});

fetch("/api/pairs").then(async r => {
  const body = await r.json();
  if (!r.ok) throw new Error(body.error);
  pairs = body;
  const open = nextOpen(-1);
  show(open >= 0 ? open : pairs.length - 1);
}).catch(e => { el("error").textContent = e.message; });
</script>
</body>
</html>
"""


def config_value(key):
    """Read one plain value from configs/data.yaml without a YAML library."""
    text = (ROOT / "configs/data.yaml").read_text(encoding="utf-8")
    values = re.findall(rf"^  {re.escape(key)}:\s*([^#\n]+?)\s*(?:#.*)?$", text, flags=re.M)
    if len(values) != 1:
        raise SystemExit(f"Expected exactly one '{key}' in configs/data.yaml")
    return values[0]


class ReviewStore:
    """Reads and updates the review form. The file on disk is the only state."""

    def __init__(self, review_path, candidates_path, manifest_path, pair_ids=None):
        self.path = Path(review_path)
        self.lock = threading.Lock()
        with open(manifest_path, encoding="utf-8", newline="") as f:
            files = {r["image_id"]: ROOT / r["path"] for r in csv.DictReader(f)}
        with open(candidates_path, encoding="utf-8", newline="") as f:
            pairs = {r["pair_id"]: (r["image_id_a"], r["image_id_b"]) for r in csv.DictReader(f)}
        form_ids = [row["pair_id"] for row in self.read()]
        self.pair_ids = form_ids if pair_ids is None else list(pair_ids)
        if len(set(self.pair_ids)) != len(self.pair_ids) or set(self.pair_ids) - set(form_ids):
            raise ValueError("The pair list has repeated IDs or IDs missing from the review form")
        self.images = {}
        for pair_id in self.pair_ids:
            sides = [files[i] for i in pairs[pair_id]]
            # IDs sort by class name, so a fixed pseudo-random order hides that hint.
            if hashlib.sha256(pair_id.encode()).digest()[0] % 2:
                sides.reverse()
            self.images[pair_id] = dict(zip(("left", "right"), sides))

    def read(self):
        """Return all rows, and fail if the form does not have the agreed columns."""
        with open(self.path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"The review form must have the columns {', '.join(COLUMNS)}")
        return rows

    def shown_rows(self):
        """Return the rows to review, in the order of the pair list."""
        rows = {row["pair_id"]: row for row in self.read()}
        return [rows[pair_id] for pair_id in self.pair_ids]

    def answer(self, pair_id, choice):
        """Save one answer by replacing the file in a single step."""
        decision, note = CHOICES[choice]
        with self.lock:
            rows = self.read()
            row = next(r for r in rows if r["pair_id"] == pair_id)
            row.update(decision=decision, note=note)
            handle, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=".pair_review_")
            try:
                with os.fdopen(handle, "w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(temporary, self.path.stat().st_mode & 0o777)
                os.replace(temporary, self.path)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        return row


class Handler(BaseHTTPRequestHandler):
    """Serves the page, the pixels and the answers."""

    def log_message(self, *args):
        """Keep the terminal quiet."""

    def reply(self, status, content_type, body):
        """Send one response."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status, value):
        """Send a JSON response."""
        self.reply(status, "application/json", json.dumps(value).encode())

    def is_local(self):
        """Reject other sites and host names that point at this machine."""
        host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        return self.headers.get("Host") == host and origin in (None, f"http://{host}")

    def do_GET(self):
        """Serve the page, the list of answers, or one image."""
        store = self.server.store
        image = re.fullmatch(r"/image/(P\d+)/(left|right)", self.path)
        if not self.is_local():
            self.reply_json(403, {"error": "Forbidden"})
        elif self.path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/api/pairs":
            try:
                self.reply_json(200, store.shown_rows())
            except (OSError, ValueError, KeyError):
                self.reply_json(500, {"error": "The review form could not be read"})
        elif image and image[1] in store.images:
            self.reply(200, "image/png", store.images[image[1]][image[2]].read_bytes())
        else:
            self.reply_json(404, {"error": "Not found"})

    def do_POST(self):
        """Save one answer."""
        store = self.server.store
        if not self.is_local() or self.path != "/api/answer":
            self.reply_json(403, {"error": "Forbidden"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pair_id, choice = body["pair_id"], body["choice"]
            valid = pair_id in store.images and choice in CHOICES
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            self.reply_json(400, {"error": "Invalid answer"})
            return
        try:
            self.reply_json(200, store.answer(pair_id, choice))
        except (OSError, ValueError, StopIteration):
            self.reply_json(500, {"error": "The review form could not be saved"})


def read_pair_list(path):
    """Read the pair IDs to show, in order."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row["pair_id"] for row in csv.DictReader(f)]


def make_server(review_path, port, pair_ids=None):
    """Create the server on 127.0.0.1."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.store = ReviewStore(
        review_path,
        ROOT / config_value("pair_candidates"),
        ROOT / config_value("manifest"),
        pair_ids,
    )
    return server


def main():
    """Start the server and open the page."""
    parser = argparse.ArgumentParser(description="Review twin pairs in the browser.")
    parser.add_argument("--review", type=Path, default=ROOT / config_value("pair_review"))
    parser.add_argument("--port", type=int, default=int(config_value("review_port")))
    parser.add_argument("--all", action="store_true", help="show every pair in the form")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    pair_ids = None if args.all else read_pair_list(ROOT / config_value("pair_audit"))
    try:
        server = make_server(args.review, args.port, pair_ids)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        raise SystemExit("The tool is already running. Stop it with Ctrl+C, then try again.")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Pairs to review: {len(server.store.pair_ids)}")
    print(f"Saving to: {args.review}\nOpen: {url}\nStop with Ctrl+C", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. All answers are saved.")


if __name__ == "__main__":
    main()
