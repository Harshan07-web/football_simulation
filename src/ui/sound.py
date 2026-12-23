"""Procedural match sound effects using numpy + pygame.mixer.

Synthesizes short audio buffers at startup with zero external sound
files required, and degrades gracefully if no audio device is available.
"""

from __future__ import annotations

import numpy as np
import pygame


class SoundFX:
    """Lightweight match SFX synthesizer with mute toggle."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.muted = False
        self._sounds = {}
        self._ready = False

    def init(self):
        if not self.enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            info = pygame.mixer.get_init()
            if not info:
                return
            freq, _fmt, channels = info
            self._sounds["kick"] = self._make_kick(freq, channels)
            self._sounds["whistle"] = self._make_whistle(freq, channels)
            self._sounds["post"] = self._make_post(freq, channels)
            self._sounds["goal"] = self._make_goal(freq, channels)
            self._ready = True
        except Exception:
            self._ready = False

    def _to_sound(self, mono_float: np.ndarray, channels: int):
        clipped = np.clip(mono_float, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        if channels >= 2:
            pcm = np.column_stack([pcm] * channels)
        return pygame.sndarray.make_sound(pcm)

    def _make_kick(self, sr: int, ch: int):
        n = int(sr * 0.09)
        t = np.linspace(0.0, 0.09, n, endpoint=False)
        env = np.exp(-t * 48.0)
        tone = np.sin(2.0 * np.pi * (140.0 * np.exp(-t * 18.0)) * t)
        return self._to_sound(tone * env * 0.55, ch)

    def _make_whistle(self, sr: int, ch: int):
        n = int(sr * 0.22)
        t = np.linspace(0.0, 0.22, n, endpoint=False)
        env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (0.22 - t) / 0.03)
        vib = 1.0 + 0.025 * np.sin(2.0 * np.pi * 38.0 * t)
        sig = (np.sin(2.0 * np.pi * 2850.0 * vib * t) * 0.65
               + np.sin(2.0 * np.pi * 3050.0 * t) * 0.35)
        return self._to_sound(sig * env * 0.28, ch)

    def _make_post(self, sr: int, ch: int):
        n = int(sr * 0.25)
        t = np.linspace(0.0, 0.25, n, endpoint=False)
        env = np.exp(-t * 14.0)
        sig = (np.sin(2.0 * np.pi * 520.0 * t) * 0.6
               + np.sin(2.0 * np.pi * 890.0 * t) * 0.4)
        return self._to_sound(sig * env * 0.45, ch)

    def _make_goal(self, sr: int, ch: int):
        n = int(sr * 0.95)
        t = np.linspace(0.0, 0.95, n, endpoint=False)
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 1.0, n)
        # Simple low-pass smoothing for crowd roar
        kernel = np.ones(16) / 16.0
        roar = np.convolve(noise, kernel, mode="same")
        env = np.minimum(1.0, t / 0.18) * np.exp(-np.maximum(0.0, t - 0.3) * 2.2)
        return self._to_sound(roar * env * 0.45, ch)

    def play(self, name: str):
        if self._ready and not self.muted and name in self._sounds:
            try:
                self._sounds[name].play()
            except Exception:
                pass

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted
