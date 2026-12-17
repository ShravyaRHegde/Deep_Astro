"""Local presentation web server for DeepAstro.

Serves the DeepAstro static dashboard from `web/`, exposes parsed project results
from `results/` and `data/processed/` at `/api/dashboard`, and serves publication
figures from `figures/`.

Usage:
    python web/server.py
"""

from __future__ import annotations

import csv
import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.live_engine import LiveDeepAstroEngine

WEB_DIR = PROJECT_ROOT / "web"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_summary.json"
LIVE_ENGINE = LiveDeepAstroEngine()


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def build_dashboard_payload() -> dict:
    """Loads verified CSV/JSON artifacts from the repository."""
    benchmark_raw = _read_csv_rows(RESULTS_DIR / "benchmark_all_14_classes.csv")
    benchmark = [
        {
            "category": r["Category"],
            "anomaly_class": r["Anomaly_Class"],
            "global_if": _to_float(r["AUROC_Global_IF"]),
            "global_lof": _to_float(r["AUROC_Global_LOF"]),
            "mcif": _to_float(r["AUROC_MCIF"]),
            "mclof": _to_float(r["AUROC_MCLOF"]),
            "mcif_adaptive": _to_float(r["AUROC_MCIF_Adaptive"]),
            "best_model": r["Best_Model"],
            "best_auroc": _to_float(r["Best_AUROC"]),
            "num_outliers": int(_to_float(r["Num_Outliers"])),
            "num_normals": int(_to_float(r["Num_Normals"])),
        }
        for r in benchmark_raw
    ]

    stress_raw = _read_csv_rows(RESULTS_DIR / "stress_test_degradation.csv")
    stress_tests = [
        {
            "mode": r["mode"],
            "degradation_type": r["degradation_type"],
            "level": r["level"],
            "anomaly_class": r["anomaly_class"],
            "global_if": _to_float(r["auroc_global_if"]),
            "global_lof": _to_float(r["auroc_global_lof"]),
            "mcif": _to_float(r["auroc_mcif"]),
            "mclof": _to_float(r["auroc_mclof"]),
            "mcif_adaptive": _to_float(r["auroc_mcif_adaptive"]),
            "best_model": r["best_model"],
            "best_auroc": _to_float(r["best_auroc"]),
            "delta_vs_baseline": _to_float(r["delta_vs_baseline"]),
        }
        for r in stress_raw
    ]

    ablation_raw = _read_csv_rows(RESULTS_DIR / "noise_augmentation_ablation.csv")
    noise_ablation = [
        {
            "condition": r["condition"],
            "anomaly_class": r["anomaly_class"],
            "before_mcif": _to_float(r["before_mcif"]),
            "after_mcif": _to_float(r["after_mcif"]),
            "before_mcif_adaptive": _to_float(r["before_mcif_adaptive"]),
            "after_mcif_adaptive": _to_float(r["after_mcif_adaptive"]),
            "before_global_lof": _to_float(r["before_global_lof"]),
            "after_global_lof": _to_float(r["after_global_lof"]),
            "before_best": _to_float(r["before_best"]),
            "after_best": _to_float(r["after_best"]),
            "delta_mcif_adaptive": _to_float(r["delta_mcif_adaptive"]),
            "delta_best": _to_float(r["delta_best"]),
        }
        for r in ablation_raw
    ]

    traj_raw = _read_csv_rows(RESULTS_DIR / "realtime_trajectories.csv")
    events_map: dict[str, dict] = {}
    for r in traj_raw:
        eid = r["event_id"]
        if eid not in events_map:
            events_map[eid] = {
                "event_id": eid,
                "true_class": r["true_class"],
                "is_anomaly": r["is_anomaly"].strip().lower() == "true",
                "peak_day": _to_float(r["peak_day"]),
                "points": [],
                "observations": [],
                "_prev_n_obs": 0,
            }
        ev = events_map[eid]
        day = int(_to_float(r["day_rel_trigger"]))
        n_obs = int(_to_float(r["n_obs_received"]))
        flux = _to_float(r["latest_flux"])
        mcif_score = _to_float(r["mcif_score"])
        adapt_z = _to_float(r["adaptive_z_score"])
        is_flagged = r["is_flagged"].strip().lower() == "true"

        ev["points"].append(
            {
                "day": day,
                "n_obs": n_obs,
                "flux": flux,
                "mcif_score": mcif_score,
                "adaptive_z": adapt_z,
                "is_flagged": is_flagged,
            }
        )
        if n_obs > ev["_prev_n_obs"]:
            ev["observations"].append({"day": day, "flux": flux, "n_obs": n_obs})
            ev["_prev_n_obs"] = n_obs

    stream_events = []
    for ev in events_map.values():
        ev.pop("_prev_n_obs", None)
        post_zero = [p for p in ev["points"] if p["day"] >= 0]
        first_flag = next((p["day"] for p in post_zero if p["is_flagged"]), None)
        ev["first_flag_day"] = first_flag
        ev["lead_days"] = round(ev["peak_day"] - first_flag, 1) if first_flag is not None else None
        ev["max_post_z"] = round(max(p["adaptive_z"] for p in post_zero), 2) if post_zero else 0.0
        stream_events.append(ev)

    dataset_summary = {}
    if SUMMARY_PATH.exists():
        with SUMMARY_PATH.open("r", encoding="utf-8") as f:
            dataset_summary = json.load(f)

    figures = [
        {
            "filename": "roc_curves_comparison.png",
            "title": "ROC Curves Across Transient Classes",
            "caption": "2x2 ROC comparison across SLSN, SNII, SNIa, and SNIbc comparing Global IF, Global LOF, MCIF, MCLOF, and MCIF + Adaptive.",
        },
        {
            "filename": "model_win_distribution.png",
            "title": "14-Class Benchmark & Model Win Distribution",
            "caption": "Full one-vs-rest AUROC across all 14 ZTF ALeRCE classes (MCIF leads overall at 0.6506 mean AUROC with 6 wins).",
        },
        {
            "filename": "adaptive_threshold_lift.png",
            "title": "Adaptive Threshold Score Separation (CaRT Dilemma)",
            "caption": "Cluster-standardized scoring separates subtle Calcium-Rich Transients (CaRT) from common supernovae.",
        },
        {
            "filename": "latent_umap_projection.png",
            "title": "2D Manifold Projection of 100D Latent Space",
            "caption": "Visualizes tight known-class clusters alongside rare out-of-distribution anomalies in the compressed latent space.",
        },
        {
            "filename": "realtime_anomaly_trajectories.png",
            "title": "Real-Time Streaming Anomaly Trajectories (-30 to +70 Days)",
            "caption": "Daily anomaly score evolution using pre-trained HostClassifier.h5 GRU weights + MCIF + Adaptive thresholding.",
        },
    ]

    model_accuracy = {
        "gru_demo_train_accuracy": 97.1,
        "gru_demo_params": 124033,
        "pretrained_gru_params": 124942,
        "latent_compression_pct": 96.2,
        "raw_floats_per_event": 2624,
        "latent_dim": 100,
        "streaming_threshold_z": 1.7772,
        "imbalanced_benchmark": [
            {"model": "Global_LOF", "strategy": "Static Global", "auroc": 0.9594, "aucpr": 0.8149, "recall_top2000": 92.6, "cart_recall": 71.4},
            {"model": "MCLOF", "strategy": "Static Global", "auroc": 0.9594, "aucpr": 0.8149, "recall_top2000": 92.6, "cart_recall": 71.4},
            {"model": "MCIF", "strategy": "Static Global", "auroc": 0.9539, "aucpr": 0.7912, "recall_top2000": 92.6, "cart_recall": 71.4},
            {"model": "Global_IForest", "strategy": "Static Global", "auroc": 0.8972, "aucpr": 0.7485, "recall_top2000": 79.6, "cart_recall": 21.4},
        ],
    }

    return {
        "benchmark": benchmark,
        "stress_tests": stress_tests,
        "noise_ablation": noise_ablation,
        "stream_events": stream_events,
        "dataset_summary": dataset_summary,
        "figures": [f for f in figures if (FIGURES_DIR / f["filename"]).exists()],
        "model_accuracy": model_accuracy,
        "live_ready": LIVE_ENGINE.is_ready,
    }


class DeepAstroHandler(BaseHTTPRequestHandler):
    """Serves static web assets, figures, and live JSON dashboard data."""

    def log_message(self, format: str, *args) -> None:
        return  # Keep console clean

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: dict) -> None:
        self._send_bytes(status, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"))

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if req_path == "/api/dashboard":
            self._send_json(200, build_dashboard_payload())
            return

        if req_path == "/api/live_status":
            self._send_json(200, {"ready": LIVE_ENGINE.is_ready, "error": LIVE_ENGINE.status_error})
            return

        if req_path == "/api/triage_batch":
            try:
                batch_size = int(query.get("batch_size", ["4"])[0])
                variant = str(query.get("variant", ["clean"])[0])
                self._send_json(200, LIVE_ENGINE.generate_triage_batch(batch_size=batch_size, variant=variant))
            except Exception as exc:
                self._send_json(503, {"error": str(exc)})
            return

        if req_path.startswith("/figures/"):
            rel = req_path[len("/figures/") :]
            target = (FIGURES_DIR / rel).resolve()
            if target.parent == FIGURES_DIR.resolve() and target.is_file():
                ctype, _ = mimetypes.guess_type(str(target))
                self._send_bytes(200, ctype or "image/png", target.read_bytes())
                return
            self._send_bytes(404, "text/plain", b"Figure not found")
            return

        if req_path == "/" or req_path == "":
            req_path = "/index.html"

        target = (WEB_DIR / req_path.lstrip("/")).resolve()
        if str(target).startswith(str(WEB_DIR.resolve())) and target.is_file():
            ctype, _ = mimetypes.guess_type(str(target))
            self._send_bytes(200, ctype or "application/octet-stream", target.read_bytes())
            return

        self._send_bytes(404, "text/plain", b"Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        try:
            params = self._read_json_body()
            if req_path == "/api/simulate":
                self._send_json(200, LIVE_ENGINE.simulate_what_if(params))
                return
            if req_path == "/api/custom_transient":
                self._send_json(200, LIVE_ENGINE.score_custom_transient(params))
                return
            self._send_json(404, {"error": f"Unknown endpoint: {req_path}"})
        except RuntimeError as exc:
            self._send_json(503, {"error": str(exc)})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    port = int(os.environ.get("PORT", "8050"))
    server = ThreadingHTTPServer(("127.0.0.1", port), DeepAstroHandler)
    LIVE_ENGINE.start_background_warmup()
    print(f"DeepAstro presentation server running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DeepAstro server.")
        server.server_close()


if __name__ == "__main__":
    main()
