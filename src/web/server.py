"""Zero-dependency local HTTP + SSE server for watching 3D matches in a browser.

Runs Match3D continuously in a background thread at 60Hz and streams
state frames + xG telemetry over Server-Sent Events (/stream) to a
standalone 3D-projected HTML5 Canvas broadcast viewer (src/web/index.html).

Usage:
    python run.py web
    python run.py web --rl --port 8000
    python run.py web --mappo
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import random
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.sim3d import Match3D, PHYSICS_HZ, FORMATION_NAMES

_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


class WebMatchServer:
    """Manages a live Match3D simulation and HTTP/SSE server."""

    def __init__(self, host="127.0.0.1", port=8000, rl=False,
                 rl_model="models/model.npz", mappo=False,
                 mappo_model="models/mappo.npz",
                 home_formation="4-4-2", away_formation="4-4-2", seed=None):
        self.host = host
        self.port = port
        self.rl_model = rl_model
        self.mappo_model = mappo_model
        self.rl_enabled = rl
        self.mappo_enabled = mappo

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._rl_agent = None
        if os.path.exists(rl_model):
            data = np.load(rl_model, allow_pickle=False)
            if "model_type" not in data:
                from rl.agent import ActorCritic
                ag = ActorCritic(12, 6, seed=0)
                ag.load(rl_model)
                self._rl_agent = ag

        self._mappo_policy = None
        if os.path.exists(mappo_model):
            from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO
            pol = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO)
            pol.load(mappo_model)
            self._mappo_policy = pol
        elif mappo:
            from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO
            self._mappo_policy = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO, seed=0)

        if self.rl_enabled and self._rl_agent is None and not self.mappo_enabled:
            self.rl_enabled = False

        self.match3d = Match3D(
            rl_agent=self._rl_agent if self.rl_enabled else None,
            rl_team="home",
            quiet=True,
            max_minutes=None,
            home_formation=home_formation,
            away_formation=away_formation,
            mappo_home=self._mappo_policy if self.mappo_enabled else None,
            record_replay=True,
        )
        self.speed = 1.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sim_error = None
        self._latest_payload = self._build_payload()
        self._sim_thread = None
        self._httpd = None

    @staticmethod
    def _compact_frame(st: dict, t: float, score: list, banner: str,
                       phase: str = "PLAY", extra: dict | None = None) -> dict:
        b = st["ball"]
        players_out = {}
        for tm in ("home", "away"):
            players_out[tm] = [
                {
                    "x": round(p["position"][0], 3),
                    "z": round(p["position"][1], 3),
                    "f": round(p["facing"], 3),
                    "sp": round(p["speed"], 2),
                    "st": round(p["stride"], 3),
                    "k": round(p["kick"], 3),
                    "gk": p["is_gk"],
                    "hb": p["has_ball"],
                    "dv": round(p.get("dive", 0.0), 2),
                    "so": p.get("sent_off", False),
                }
                for p in st["players"][tm]
            ]
        data = {
            "t": round(t, 3),
            "score": score,
            "carrier": st.get("carrier_name", ""),
            "banner": banner,
            "phase": phase,
            "ball": {
                "x": round(b["position"][0], 3),
                "y": round(b["height"], 3),
                "z": round(b["position"][1], 3),
                "vx": round(b["velocity"][0], 2),
                "vz": round(b["velocity"][1], 2),
            },
            "players": players_out,
        }
        if extra:
            data.update(extra)
        return data

    def _build_payload(self) -> bytes:
        st = self.match3d.get_render_states()
        cues = self.match3d.consume_audio_events()
        extra = {
            "paused": self.match3d.paused,
            "rl": self.rl_enabled and (self.match3d.rl_agent is not None),
            "mappo": self.mappo_enabled and (self.match3d.mappo_policies["home"] is not None),
            "speed": self.speed,
            "formations": self.match3d.formations,
            "stats": self.match3d.stats,
            "replay_len": len(self.match3d.replay_log),
            "cues": cues,
        }
        data = self._compact_frame(
            st,
            self.match3d.elapsed_seconds,
            [self.match3d.home_goals, self.match3d.away_goals],
            self.match3d.banner_text if self.match3d.banner_timer > 0.0 else "",
            self.match3d._phase,
            extra=extra,
        )
        return json.dumps(data, separators=(",", ":")).encode("utf-8")

    def _sim_loop(self):
        fixed_dt = 1.0 / PHYSICS_HZ
        last = time.perf_counter()
        acc = 0.0
        while not self._stop.is_set():
            now = time.perf_counter()
            dt = min(now - last, 0.1)
            last = now
            with self._lock:
                try:
                    if not self.match3d.paused and not self.match3d.finished:
                        acc += dt * self.speed
                        steps = 0
                        while acc >= fixed_dt and steps < 6:
                            self.match3d.step_physics(fixed_dt)
                            acc -= fixed_dt
                            steps += 1
                    self._latest_payload = self._build_payload()
                except Exception as exc:
                    self._sim_error = exc
                    break
            time.sleep(1.0 / 60.0)

    def get_latest_payload(self) -> bytes:
        with self._lock:
            return self._latest_payload

    def get_replay_payload(self, index: int) -> bytes:
        with self._lock:
            log = self.match3d.replay_log
            if not log:
                return self._latest_payload
            idx = max(0, min(len(log) - 1, index))
            rec = log[idx]
            frame = self._compact_frame(
                rec["states"], rec["t"], rec["score"], rec["banner"],
                extra={"scrub_idx": idx, "replay_len": len(log)},
            )
            return json.dumps(frame, separators=(",", ":")).encode("utf-8")

    def handle_control(self, cmd: dict) -> dict:
        action = cmd.get("action")
        with self._lock:
            if action == "pause":
                self.match3d.paused = not self.match3d.paused
            elif action == "reset":
                self.match3d.reset()
            elif action == "toggle_rl":
                if self._rl_agent is not None:
                    self.rl_enabled = not self.rl_enabled
                    self.match3d.rl_agent = self._rl_agent if self.rl_enabled else None
            elif action == "toggle_mappo":
                if self._mappo_policy is not None:
                    self.mappo_enabled = not self.mappo_enabled
                    self.match3d.mappo_policies["home"] = (
                        self._mappo_policy if self.mappo_enabled else None)
            elif action == "set_formation":
                form = str(cmd.get("value", "4-4-2"))
                if form in FORMATION_NAMES:
                    self.match3d.set_formation("home", form)
            elif action == "set_speed":
                val = float(cmd.get("value", 1.0))
                self.speed = max(0.25, min(4.0, val))
            self._latest_payload = self._build_payload()
            return {
                "ok": True,
                "paused": self.match3d.paused,
                "rl": self.rl_enabled and (self.match3d.rl_agent is not None),
                "mappo": self.mappo_enabled and (self.match3d.mappo_policies["home"] is not None),
                "speed": self.speed,
                "formations": self.match3d.formations,
            }

    def start(self):
        server_ref = self
        with open(_HTML_PATH, "rb") as fh:
            html_bytes = fh.read()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                elif parsed.path == "/api/state":
                    payload = server_ref.get_latest_payload()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif parsed.path == "/api/replay":
                    qs = parse_qs(parsed.query)
                    idx = int(qs.get("index", ["0"])[0])
                    payload = server_ref.get_replay_payload(idx)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif parsed.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while not server_ref._stop.is_set():
                            payload = server_ref.get_latest_payload()
                            self.wfile.write(b"data: " + payload + b"\n\n")
                            self.wfile.flush()
                            time.sleep(1.0 / 30.0)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path != "/api/control":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    cmd = json.loads(raw.decode("utf-8"))
                    res = server_ref.handle_control(cmd)
                except Exception as exc:
                    body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class ReusableHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

            def handle_error(self, request, client_address):
                exc = sys.exc_info()[1]
                if isinstance(exc, (BrokenPipeError, ConnectionResetError,
                                    ConnectionAbortedError, OSError)):
                    return
                super().handle_error(request, client_address)

        self._httpd = ReusableHTTPServer((self.host, self.port), Handler)
        self.port = self._httpd.server_address[1]
        self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self._sim_thread.start()
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self):
        self._stop.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=2.0)
        self.match3d.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rl", action="store_true",
                        help="enable RL agent for home team")
    parser.add_argument("--mappo", action="store_true",
                        help="enable continuous multi-agent PPO for home team")
    parser.add_argument("--rl-model", default="models/model.npz")
    parser.add_argument("--mappo-model", default="models/mappo.npz")
    parser.add_argument("--home-formation", default="4-4-2", choices=FORMATION_NAMES)
    parser.add_argument("--away-formation", default="4-4-2", choices=FORMATION_NAMES)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    srv = WebMatchServer(
        host=args.host, port=args.port, rl=args.rl,
        rl_model=args.rl_model, mappo=args.mappo, mappo_model=args.mappo_model,
        home_formation=args.home_formation, away_formation=args.away_formation,
        seed=args.seed,
    )
    url = srv.start()
    print(f"Football Simulation 3D Web Server running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
