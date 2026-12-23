"""Training dashboard with live stats and agent watching.

A Pygame front end for training the RL agent. Training runs on a
background thread so the window stays responsive, and the live
win-rate / goals graph updates after every evaluation interval.

Usage:
    python run.py train-ui
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import threading

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.match_sim import ACTION_NAMES
from rl.agent import ActorCritic
from rl.env import FootballEnv, ACTIONS
from rl.train import evaluate


# --------------------------------------------------------------------------- #
# layout / colours
# --------------------------------------------------------------------------- #
WIDTH = 980
HEIGHT = 700
FPS = 30

PANEL = (22, 26, 34)
PANEL2 = (30, 36, 46)
INK = (230, 234, 241)
MUTED = (150, 160, 175)
ACCENT = (70, 130, 250)
GREEN = (60, 200, 110)
RED = (235, 80, 80)
YELLOW = (240, 190, 70)
GRAPH_LINE = (70, 130, 250)

BUTTON = (45, 55, 70)
BUTTON_HOVER = (70, 85, 105)
BUTTON_DISABLED = (35, 42, 52)


def draw_text(surface, font, text, x, y, color=INK, center=False):
    img = font.render(text, True, color)
    rect = img.get_rect()
    if center:
        rect.center = (x, y)
    else:
        rect.topleft = (x, y)
    surface.blit(img, rect)


class Button:
    def __init__(self, x, y, w, h, label, disabled=False):
        self.rect = pygame.Rect(x, y, w, h)
        self.label = label
        self.disabled = disabled
        self.hover = False

    def draw(self, surface, font):
        color = BUTTON_DISABLED if self.disabled else (
            BUTTON_HOVER if self.hover else BUTTON)
        pygame.draw.rect(surface, color, self.rect, border_radius=6)
        pygame.draw.rect(surface, ACCENT if not self.disabled else MUTED,
                         self.rect, width=2, border_radius=6)
        draw_text(surface, font, self.label,
                  self.rect.centerx, self.rect.centery,
                  center=True)

    def update_hover(self, mx, my):
        if not self.disabled:
            self.hover = self.rect.collidepoint(mx, my)

    def clicked(self, event):
        return (not self.disabled and event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1 and self.rect.collidepoint(event.pos))


# --------------------------------------------------------------------------- #
# training controller (runs on a background thread)
# --------------------------------------------------------------------------- #
class TrainController:
    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle"      # idle | training | done | stopped | error
        self.episode = 0
        self.episodes = 2000
        self.eval_every = 50
        self.eval_episodes = 15
        self.seed = 0
        self.lr = 1e-3
        self.gamma = 0.99
        self.entropy = 0.01

        self.history = []         # list of metric dicts
        self.best_win_rate = -1.0
        self.latest_model = "models/model.npz"
        self.best_model = "models/model_best.npz"
        self.error = ""

        self._thread = None

    # -- control ----------------------------------------------------------- #
    def start(self):
        with self.lock:
            if self.status == "training":
                return False
            self.status = "training"
            self.episode = 0
            self.history = []
            self.best_win_rate = -1.0
            self.error = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        with self.lock:
            if self.status == "training":
                self.status = "stopped"

    def _run(self):
        try:
            random.seed(self.seed)
            np.random.seed(self.seed)
            env = FootballEnv(learning_team="home", quiet=True)
            obs_dim = env.reset().shape[0]
            agent = ActorCritic(obs_dim, len(ACTIONS),
                                lr=self.lr, gamma=self.gamma,
                                entropy_coef=self.entropy, seed=self.seed)

            os.makedirs("models", exist_ok=True)

            for ep in range(1, self.episodes + 1):
                with self.lock:
                    if self.status == "stopped":
                        break

                obs = env.reset()
                done = False
                while not done:
                    action = agent.act(obs)
                    obs, reward, done, info = env.step(action)
                    agent.rewards.append(reward)
                agent.learn()

                if ep % self.eval_every == 0 or ep == self.episodes:
                    metrics = evaluate(env, agent,
                                       episodes=self.eval_episodes)
                    win_rate = metrics["wins"] / self.eval_episodes
                    record = {
                        "ep": ep,
                        "wins": metrics["wins"],
                        "draws": metrics["draws"],
                        "losses": metrics["losses"],
                        "gf": round(metrics["gf"], 2),
                        "ga": round(metrics["ga"], 2),
                        "win_rate": round(win_rate, 3),
                    }
                    with self.lock:
                        self.episode = ep
                        self.history.append(record)
                        if win_rate > self.best_win_rate:
                            self.best_win_rate = win_rate
                            agent.save(self.best_model)
                        agent.save(self.latest_model)

            with self.lock:
                self.status = "done" if self.status != "stopped" else "stopped"
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.status = "error"
                self.error = str(exc)

    # -- snapshot for rendering ------------------------------------------- #
    def snapshot(self):
        with self.lock:
            return {
                "status": self.status,
                "episode": self.episode,
                "history": list(self.history),
                "best_win_rate": self.best_win_rate,
                "error": self.error,
            }


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
class TrainUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Football Simulation — RL Training")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)
        self.big = pygame.font.SysFont("arial", 28, bold=True)
        self.title_font = pygame.font.SysFont("arial", 34, bold=True)
        self.tiny = pygame.font.SysFont("arial", 14)

        self.controller = TrainController()

        # config defaults
        self.cfg = {
            "episodes": "2000",
            "eval_every": "50",
            "eval_episodes": "15",
            "seed": "0",
            "lr": "0.001",
            "gamma": "0.99",
            "entropy": "0.01",
        }
        self.cfg_edit = None  # which field is being edited

        self.msg = ""           # transient message
        self.msg_timer = 0

        y_btn = 150
        self.btn_start = Button(24, y_btn, 145, 40, "Start Training")
        self.btn_stop = Button(179, y_btn, 95, 40, "Stop", disabled=True)
        self.btn_watch_latest = Button(284, y_btn, 175, 40, "Watch Latest Model")
        self.btn_watch_best = Button(469, y_btn, 165, 40, "Watch Best Model")
        self.btn_quit = Button(WIDTH - 110 - 24, y_btn, 110, 40, "Quit")
        self.buttons = (
            self.btn_start, self.btn_stop, self.btn_watch_latest,
            self.btn_watch_best, self.btn_quit,
        )

    # -- helpers ---------------------------------------------------------- #
    def status_color(self, status):
        return {
            "idle": MUTED,
            "training": ACCENT,
            "done": GREEN,
            "stopped": YELLOW,
            "error": RED,
        }.get(status, INK)

    def run_training(self):
        try:
            episodes = int(self.cfg["episodes"])
            eval_every = int(self.cfg["eval_every"])
            eval_episodes = int(self.cfg["eval_episodes"])
            seed = int(self.cfg["seed"])
            lr = float(self.cfg["lr"])
            gamma = float(self.cfg["gamma"])
            entropy = float(self.cfg["entropy"])
        except ValueError:
            self.set_msg("Invalid numeric config value")
            return
        if episodes < 1 or eval_every < 1 or eval_episodes < 1:
            self.set_msg("Episodes, eval every, and eval episodes must be >= 1")
            return
        if lr <= 0 or not (0.0 <= gamma <= 1.0) or entropy < 0:
            self.set_msg("Invalid LR (>0), Gamma (0..1), or Entropy (>=0)")
            return
        self.controller.episodes = episodes
        self.controller.eval_every = eval_every
        self.controller.eval_episodes = eval_episodes
        self.controller.seed = seed
        self.controller.lr = lr
        self.controller.gamma = gamma
        self.controller.entropy = entropy
        self.controller.start()

    def set_msg(self, text, t=180):
        self.msg = text
        self.msg_timer = t

    def watch(self, model_path):
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        full_model = (model_path if os.path.isabs(model_path)
                      else os.path.join(project_root, model_path))
        if not os.path.exists(full_model):
            self.set_msg(f"Model not found: {model_path}")
            return
        self.set_msg(f"Launching watch for {model_path} ...")
        run_py = os.path.join(project_root, "run.py")
        if os.name == "nt":
            runner = (
                "import runpy, sys; "
                "sys.argv = sys.argv[1:]; "
                "runpy.run_path(sys.argv[0], run_name='__main__'); "
                "input('\\nPress Enter to close...')"
            )
            subprocess.Popen(
                [sys.executable, "-c", runner, run_py, "watch", full_model],
                cwd=project_root,
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
        else:
            subprocess.Popen(
                [sys.executable, run_py, "watch", full_model],
                cwd=project_root,
            )

    # -- drawing ---------------------------------------------------------- #
    def draw_panel(self, x, y, w, h):
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, PANEL2, rect, border_radius=8)
        pygame.draw.rect(self.screen, (55, 65, 80), rect, width=1, border_radius=8)

    def draw_button_row(self):
        self.btn_start.disabled = self.controller.status == "training"
        self.btn_stop.disabled = self.controller.status != "training"
        for b in self.buttons:
            b.draw(self.screen, self.font)

    def draw_config(self, y):
        x = 24
        field_w = 95
        gap = 14
        labels = [("Episodes", "episodes"), ("Eval every", "eval_every"),
                  ("Eval episodes", "eval_episodes"), ("Seed", "seed"),
                  ("LR", "lr"), ("Gamma", "gamma"), ("Entropy", "entropy")]
        for label, key in labels:
            draw_text(self.screen, self.tiny, label, x, y - 20, MUTED)
            active = self.cfg_edit == key
            box_color = ACCENT if active else (55, 65, 80)
            rect = pygame.Rect(x, y, field_w, 26)
            pygame.draw.rect(self.screen, box_color, rect, border_radius=4)
            pygame.draw.rect(self.screen, (90, 105, 125), rect,
                             width=1, border_radius=4)
            draw_text(self.screen, self.font, self.cfg[key], x + 8, y + 5,
                      color=INK if active else MUTED)
            x += field_w + gap

    def draw_status(self, y):
        snap = self.controller.snapshot()
        status = snap["status"]
        draw_text(self.screen, self.font, "Status:", 24, y, MUTED)
        draw_text(self.screen, self.big, status.upper(),
                  24 + self.font.size("Status:")[0] + 10, y - 4,
                  color=self.status_color(status))
        draw_text(self.screen, self.font,
                  f"Episode: {snap['episode']} / {self.controller.episodes}",
                  300, y, MUTED)
        if snap["error"]:
            draw_text(self.screen, self.font, f"Error: {snap['error']}",
                      24, y + 30, RED)

    def draw_metrics(self, y):
        snap = self.controller.snapshot()
        hist = snap["history"]
        if not hist:
            draw_text(self.screen, self.font, "No evaluation data yet.",
                      24, y, MUTED)
            return
        latest = hist[-1]
        col_x = [24, 240, 430, 620]
        draw_text(self.screen, self.font, "Last evaluation:", col_x[0], y, MUTED)
        draw_text(self.screen, self.font,
                  f"Wins {latest['wins']}  Draws {latest['draws']}  "
                  f"Losses {latest['losses']}", col_x[1], y)
        draw_text(self.screen, self.font,
                  f"GF {latest['gf']:.2f}  GA {latest['ga']:.2f}", col_x[2], y)
        draw_text(self.screen, self.font,
                  f"Win rate {latest['win_rate']*100:.1f}%", col_x[3], y)
        draw_text(self.screen, self.font,
                  f"Best win rate: {snap['best_win_rate']*100:.1f}%",
                  24, y + 26, GREEN if snap["best_win_rate"] >= 0 else MUTED)

    def draw_graph(self, x, y, w, h):
        snap = self.controller.snapshot()
        hist = snap["history"]
        self.draw_panel(x, y, w, h)
        draw_text(self.screen, self.big, "Win rate over episodes",
                  x + 14, y + 10, INK)
        if len(hist) < 2:
            draw_text(self.screen, self.font,
                      "Run training to see the graph.", x + 14, y + 42, MUTED)
            return
        # plot area
        gx = x + 38
        gy = y + 48
        gw = w - 54
        gh = h - 70
        eps = [r["ep"] for r in hist]
        rates = [r["win_rate"] for r in hist]
        x_min, x_max = eps[0], eps[-1]
        if x_max == x_min:
            x_max = x_min + 1
        y_min, y_max = 0.0, 1.0

        def px(ep):
            return gx + (ep - x_min) / (x_max - x_min) * gw

        def py(rate):
            return gy + gh - (rate - y_min) / (y_max - y_min) * gh

        # axes
        pygame.draw.line(self.screen, (55, 65, 80), (gx, gy + gh),
                         (gx + gw, gy + gh), 1)
        pygame.draw.line(self.screen, (55, 65, 80), (gx, gy),
                         (gx, gy + gh), 1)
        draw_text(self.screen, self.tiny, "0.0", gx - 28, gy + gh - 8, MUTED)
        draw_text(self.screen, self.tiny, "1.0", gx - 28, gy - 8, MUTED)
        draw_text(self.screen, self.tiny, str(x_min), gx - 6, gy + gh + 6, MUTED)
        draw_text(self.screen, self.tiny, str(x_max),
                  gx + gw - 24, gy + gh + 6, MUTED)

        # line
        points = [(px(e), py(r)) for e, r in zip(eps, rates)]
        if len(points) > 1:
            pygame.draw.lines(self.screen, GRAPH_LINE, False, points, 2)
        for pt in points:
            pygame.draw.circle(self.screen, GRAPH_LINE, (int(pt[0]), int(pt[1])), 3)

    def draw_log(self, x, y, w, h):
        self.draw_panel(x, y, w, h)
        draw_text(self.screen, self.big, "Recent evaluations",
                  x + 14, y + 10, INK)
        snap = self.controller.snapshot()
        hist = snap["history"]
        show = hist[-12:]
        yy = y + 46
        draw_text(self.screen, self.tiny,
                  "  ep   W   D   L     GF    GA    win%", x + 14, yy, MUTED)
        yy += 20
        for r in show:
            line = (f"{r['ep']:>4}  {r['wins']:>2}  {r['draws']:>2}  "
                    f"{r['losses']:>2}   {r['gf']:>4.2f}  {r['ga']:>4.2f}  "
                    f"{r['win_rate']*100:>5.1f}%")
            draw_text(self.screen, self.font, line, x + 14, yy, INK)
            yy += 22

    def draw(self):
        self.screen.fill(PANEL)

        # header
        draw_text(self.screen, self.title_font, "RL Training Dashboard",
                  24, 20, ACCENT)
        draw_text(self.screen, self.tiny,
                  "Pure-numpy actor-critic • Barcelona vs Madrid",
                  24, 56, MUTED)

        # config
        self.draw_config(110)
        self.draw_button_row()

        # status / metrics
        self.draw_status(205)
        self.draw_metrics(205 + 34)

        # bottom columns: log (left) + graph (right)
        self.draw_log(24, 300, 456, 355)
        gx = 500
        self.draw_graph(gx, 300, WIDTH - gx - 24, 355)

        # transient message / hint
        if self.msg and self.msg_timer > 0:
            draw_text(self.screen, self.font, self.msg, 24, HEIGHT - 34,
                      YELLOW)
        else:
            draw_text(self.screen, self.tiny,
                      "Hint: edit a config field, then press Start Training.",
                      24, HEIGHT - 30, MUTED)

        pygame.display.flip()

    # -- input ------------------------------------------------------------ #
    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if self.cfg_edit is not None:
                if event.key == pygame.K_RETURN:
                    self.cfg_edit = None
                elif event.key == pygame.K_BACKSPACE:
                    self.cfg[self.cfg_edit] = self.cfg[self.cfg_edit][:-1]
                elif event.unicode and event.unicode.isprintable():
                    self.cfg[self.cfg_edit] += event.unicode
                return True

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            # config field activation
            x = 24
            field_w = 95
            gap = 14
            y = 110
            keys = ["episodes", "eval_every", "eval_episodes", "seed",
                    "lr", "gamma", "entropy"]
            for key in keys:
                rect = pygame.Rect(x, y, field_w, 26)
                if rect.collidepoint(mx, my):
                    self.cfg_edit = key
                    return True
                x += field_w + gap
            self.cfg_edit = None

            if self.btn_start.clicked(event):
                self.run_training()
                return True
            if self.btn_stop.clicked(event):
                self.controller.stop()
                self.set_msg("Stopping after current episode ...")
                return True
            if self.btn_watch_latest.clicked(event):
                self.watch(self.controller.latest_model)
                return True
            if self.btn_watch_best.clicked(event):
                self.watch(self.controller.best_model)
                return True
            if self.btn_quit.clicked(event):
                return False

        if event.type == pygame.QUIT:
            return False
        return True

    def run(self):
        running = True
        while running:
            mx, my = pygame.mouse.get_pos()
            self.btn_start.update_hover(mx, my)
            self.btn_stop.update_hover(mx, my)
            self.btn_watch_latest.update_hover(mx, my)
            self.btn_watch_best.update_hover(mx, my)
            self.btn_quit.update_hover(mx, my)

            for event in pygame.event.get():
                if not self.handle_event(event):
                    running = False

            if self.msg_timer > 0:
                self.msg_timer -= 1

            self.draw()
            self.clock.tick(FPS)

        if self.controller.status == "training":
            self.controller.stop()
        pygame.quit()


def main():
    TrainUI().run()


if __name__ == "__main__":
    main()
