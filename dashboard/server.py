"""Serve saved Week 12 results, dynamic chart data, local 309k OSM map search, and inference."""
import argparse
import csv
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib
import numpy as np

DASHBOARD = Path(__file__).resolve().parent
ROOT = DASHBOARD.parent
TOKEN = re.compile(r"(?u)\b\w\w+\b")
MAX_NAME = 200
MAX_BODY = 4096
STOP_TOKENS = {"di", "ke", "dan", "the", "of", "and", "in", "jl", "jalan", "no", "rt", "rw"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


DEFAULT_ACTIVE_RUN = {
    "run_id": "run-20261129-201000",
    "week11_rules_run_id": "run-20261117-010632",
}


def load_active_run():
    for candidate in (DASHBOARD / "ACTIVE_RUN.json", ROOT / "docs/week12/ACTIVE_RUN.json"):
        if candidate.is_file():
            return load_json(candidate)
    return dict(DEFAULT_ACTIVE_RUN)


class SavedRun:
    def __init__(self):
        active = load_active_run()
        run_id = active["run_id"]
        w11_id = active.get("week11_rules_run_id", "run-20261117-010632")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid saved run ID")

        run_path = ROOT / "runs/week12" / run_id
        state = load_json(run_path / "state.json")
        if state["status"] != "completed":
            raise ValueError(f"Run {run_id} is incomplete")

        model_path = ROOT / "models/week12" / run_id / "model.joblib"
        with model_path.open("rb") as artifact:
            if hashlib.file_digest(artifact, "sha256").hexdigest() != state["model_sha256"]:
                raise ValueError("Saved model checksum mismatch")
            artifact.seek(0)
            self.model = joblib.load(artifact)

        cfg = load_json(ROOT / "models/week12" / run_id / "config.json")
        comparison = load_json(run_path / "comparison.json")
        abstention = load_json(run_path / "abstention_curve.json")
        error_diff = load_json(run_path / "error_diff.json")
        rules = load_json(ROOT / "runs/week11" / w11_id / "rules.json")

        self.cues = rules["cues"]
        self.fallback = rules["majority_fallback"]
        self.classes = cfg["classes"]
        self._last_nominatim = 0.0
        self._nominatim_lock = threading.Lock()

        # Build fast local search index across all 309,652 cleaned OSM POIs
        self.places = []
        self.by_exact = defaultdict(list)
        self.by_token = defaultdict(list)
        train_counts = Counter()

        for split in ("train", "val", "test"):
            with (ROOT / "training" / f"{split}.csv").open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    idx = len(self.places)
                    name = r["name"]
                    norm = " ".join(name.lower().split())
                    label = r["label"]
                    if split == "train":
                        train_counts[label] += 1
                    self.places.append(
                        (
                            name,
                            norm,
                            label,
                            r["osm_type"],
                            int(r["osm_id"]),
                            round(float(r["lat"]), 6),
                            round(float(r["lon"]), 6),
                            split,
                        )
                    )
                    self.by_exact[norm].append(idx)
                    for tok in set(TOKEN.findall(norm)):
                        self.by_token[tok].append(idx)

        # Build 12x12 top-class confusion submatrix from persisted confusion.npy
        cm = np.load(run_path / "confusion.npy")
        top12 = [c for c, _ in train_counts.most_common(12)]
        ids = [self.classes.index(c) for c in top12]
        submatrix = cm[np.ix_(ids, ids)].tolist()
        row_totals = [int(cm[i].sum()) for i in ids]

        best = comparison["selected_best"]
        self.summary = {
            "run_id": run_id,
            "best_id": best["id"],
            "best_description": best["description"],
            "classes": len(self.classes),
            "val_rows": 30971,
            "total_indexed_pois": len(self.places),
            "converged": best["converged"],
            "model": {
                "accuracy": best["accuracy"],
                "macro_f1": best["macro_f1"],
                "weighted_f1": best["weighted_f1"],
                "fit_seconds": best["fit_seconds"],
            },
            "baselines": comparison["baselines"],
            "peak_task_ram_gib": comparison["peak_task_ram_gib"],
            "peak_temp_c": comparison["peak_temp_c"],
        }

        self.charts_data = {
            "run_id": run_id,
            "baselines": comparison["baselines"],
            "experiments": comparison["experiments"],
            "selected_best_id": best["id"],
            "abstention": abstention,
            "error_diff": error_diff,
            "confusion": {
                "labels": top12,
                "matrix": submatrix,
                "row_totals": row_totals,
            },
        }

        self.assets = {
            "/": (DASHBOARD / "index.html", "text/html; charset=utf-8"),
            "/app.css": (DASHBOARD / "app.css", "text/css; charset=utf-8"),
            "/app.js": (DASHBOARD / "app.js", "text/javascript; charset=utf-8"),
        }

    def _format_place(self, idx: int) -> dict:
        name, _, label, osm_type, osm_id, lat, lon, split = self.places[idx]
        return {
            "name": name,
            "label": label,
            "osm_type": osm_type,
            "osm_id": osm_id,
            "lat": lat,
            "lon": lon,
            "split": split,
            "osm_url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
        }

    def search_local(self, query: str, limit: int = 25) -> dict:
        norm = " ".join(query.lower().split())
        tokens = [t for t in TOKEN.findall(norm) if t not in STOP_TOKENS]
        if not tokens:
            tokens = TOKEN.findall(norm)

        # Tier 1: Exact normalized name matches
        exact_ids = list(self.by_exact.get(norm, ()))
        if exact_ids:
            return {
                "query": query,
                "match_mode": "exact",
                "matched_token": None,
                "total_matches": len(exact_ids),
                "places": [self._format_place(i) for i in exact_ids[:limit]],
            }

        # Tier 2: All query tokens present in the same place name
        if tokens and all(t in self.by_token for t in tokens):
            ordered = sorted(set(tokens), key=lambda t: len(self.by_token[t]))
            cand = set(self.by_token[ordered[0]])
            for t in ordered[1:]:
                cand &= set(self.by_token[t])
                if not cand:
                    break
            if cand:
                ranked = sorted(cand, key=lambda i: (len(self.places[i][1]), self.places[i][4]))
                return {
                    "query": query,
                    "match_mode": "close",
                    "matched_token": None,
                    "total_matches": len(ranked),
                    "places": [self._format_place(i) for i in ranked[:limit]],
                }

        # Tier 3: Similar fallback — pick the most informative matching non-numeric word
        present = [t for t in dict.fromkeys(tokens) if t in self.by_token and len(t) >= 3 and not t.isdigit()]
        if present:
            # Prefer longer words (>=4 chars) with specific hit counts (3..5000)
            long_toks = [t for t in present if len(t) >= 4]
            cand_pool = long_toks if long_toks else present
            specific = [t for t in cand_pool if 3 <= len(self.by_token[t]) <= 5000]
            pool = specific if specific else cand_pool
            best_tok = min(pool, key=lambda t: (len(self.by_token[t]), -len(t), t))
            sim_ids = self.by_token[best_tok]
            return {
                "query": query,
                "match_mode": "similar",
                "matched_token": best_tok,
                "total_matches": len(sim_ids),
                "places": [self._format_place(i) for i in sim_ids[: min(limit, 20)]],
            }

        return {
            "query": query,
            "match_mode": "none",
            "matched_token": None,
            "total_matches": 0,
            "places": [],
        }

    def search_nominatim(self, query: str) -> dict:
        with self._nominatim_lock:
            now = time.monotonic()
            wait = 1.05 - (now - self._last_nominatim)
            if wait > 0:
                time.sleep(wait)
            self._last_nominatim = time.monotonic()

        params = urllib.parse.urlencode(
            {"q": query, "format": "jsonv2", "countrycodes": "id", "limit": "10"}
        )
        req = urllib.request.Request(
            f"https://nominatim.openstreetmap.org/search?{params}",
            headers={"User-Agent": "BigDataPOI-Dashboard/1.0 (UMY Academic Project)"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            items = json.loads(resp.read().decode("utf-8"))

        places = []
        for it in items:
            osm_type = it.get("osm_type", "node")
            osm_id = it.get("osm_id", 0)
            cat = f"{it.get('category', 'osm')}={it.get('type', 'place')}"
            places.append(
                {
                    "name": it.get("display_name", query),
                    "label": cat,
                    "osm_type": osm_type,
                    "osm_id": osm_id,
                    "lat": round(float(it["lat"]), 6),
                    "lon": round(float(it["lon"]), 6),
                    "split": "live-osm",
                    "osm_url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
                }
            )
        return {
            "query": query,
            "match_mode": "nominatim" if places else "none",
            "matched_token": None,
            "total_matches": len(places),
            "places": places,
        }

    def predict(self, name: str):
        features_step, classifier = (step for _, step in self.model.steps)
        features = features_step.transform([name])
        scores = classifier.predict_proba(features)[0]
        ranked = sorted(
            range(len(scores)), key=lambda index: (-scores[index], classifier.classes_[index])
        )[:3]
        matches = set(TOKEN.findall(name.lower())) & self.cues.keys()
        keyword = min(
            matches,
            key=lambda word: (-self.cues[word][1], -self.cues[word][2], word),
            default=None,
        )
        return {
            "name": name,
            "top": [
                {"label": str(classifier.classes_[index]), "score": float(scores[index])}
                for index in ranked
            ],
            "has_features": bool(features.nnz),
            "active_features": int(features.nnz),
            "rule": {
                "label": self.cues[keyword][0] if keyword else self.fallback,
                "keyword": keyword,
            },
            "map_search": self.search_local(name),
        }


class DashboardHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def log_message(self, format_string, *args):
        pass

    def respond(self, status, content_type, body, head_only=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' https://unpkg.com; "
            "style-src 'self' 'unsafe-inline' https://unpkg.com; "
            "img-src 'self' data: https://*.tile.openstreetmap.org https://unpkg.com; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def respond_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.respond(status, "application/json; charset=utf-8", body)

    def fail(self, status, message):
        self.respond_json(status, {"error": message})

    def allowed_host(self):
        return self.headers.get("Host") in self.server.allowed_hosts

    def do_HEAD(self):
        if not self.allowed_host():
            self.respond(403, "application/json; charset=utf-8", b"", head_only=True)
            return
        path = urlsplit(self.path).path
        if path in self.server.run.assets:
            asset, content_type = self.server.run.assets[path]
            self.respond(200, content_type, asset.read_bytes(), head_only=True)
        elif path in {"/api/summary", "/api/charts"}:
            payload = self.server.run.summary if path == "/api/summary" else self.server.run.charts_data
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.respond(200, "application/json; charset=utf-8", body, head_only=True)
        else:
            self.respond(404, "application/json; charset=utf-8", b"", head_only=True)

    def do_GET(self):
        if not self.allowed_host():
            self.fail(403, "Akses ditolak: host tidak diizinkan.")
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/api/summary":
            self.respond_json(200, self.server.run.summary)
        elif path == "/api/charts":
            self.respond_json(200, self.server.run.charts_data)
        elif path == "/api/nominatim":
            q = (parse_qs(parsed.query).get("q") or [""])[0].strip()
            if not 0 < len(q) <= MAX_NAME:
                self.fail(400, f"Masukkan nama dengan panjang 1–{MAX_NAME} karakter.")
                return
            try:
                self.respond_json(200, self.server.run.search_nominatim(q))
            except (urllib.error.URLError, TimeoutError, ValueError):
                self.fail(502, "Gagal menghubungi layanan OpenStreetMap Nominatim.")
        elif path in self.server.run.assets:
            asset, content_type = self.server.run.assets[path]
            self.respond(200, content_type, asset.read_bytes())
        else:
            self.fail(404, "Halaman tidak ditemukan.")

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.allowed_host() or (
            origin is not None and origin not in self.server.allowed_origins
        ):
            self.fail(403, "Akses ditolak: origin atau host tidak diizinkan.")
            return
        if urlsplit(self.path).path != "/api/predict":
            self.fail(404, "Halaman tidak ditemukan.")
            return
        if self.headers.get_content_type() != "application/json":
            self.fail(415, "Kirim masukan sebagai JSON.")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY:
                self.fail(413, "Masukan terlalu panjang.")
                return
            if length < 1:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            name = data.get("name") if isinstance(data, dict) else None
        except (ValueError, TimeoutError):
            self.fail(400, "Masukan tidak dapat dibaca.")
            return
        name = name.strip() if isinstance(name, str) else ""
        if not 0 < len(name) <= MAX_NAME:
            self.fail(400, f"Masukkan nama dengan panjang 1–{MAX_NAME} karakter.")
            return
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            self.fail(400, "Masukkan nama dengan karakter Unicode yang valid.")
            return
        self.respond_json(200, self.server.run.predict(name))


def build_allowlists(port: int, public_hosts: list[str]):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    for raw in public_hosts:
        for item in raw.split(","):
            host = item.strip()
            if not host:
                continue
            allowed_hosts.add(host)
            allowed_origins.add(f"https://{host}")
            allowed_origins.add(f"http://{host}")
            if ":" not in host:
                allowed_hosts.add(f"{host}:443")
                allowed_hosts.add(f"{host}:80")
    return allowed_hosts, allowed_origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("DASHBOARD_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "8765")))
    parser.add_argument(
        "--public-host",
        action="append",
        default=[],
        help="Additional allowed Host header(s) for public reverse-proxy hosting.",
    )
    args = parser.parse_args()
    env_hosts = os.environ.get("DASHBOARD_PUBLIC_HOSTS", "")
    public_hosts = ([env_hosts] if env_hosts else []) + list(args.public_host)

    run = SavedRun()
    with ThreadingHTTPServer((args.host, args.port), DashboardHandler) as server:
        server.run = run
        server.allowed_hosts, server.allowed_origins = build_allowlists(
            server.server_port, public_hosts
        )
        print(
            f"Dasbor POI Minggu 12 ({len(run.places):,} tempat OSM) · http://{args.host}:{server.server_port}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
