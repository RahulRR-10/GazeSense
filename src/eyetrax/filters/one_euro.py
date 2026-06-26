"""1-Euro Filter for gaze pointer smoothing.

The 1€ filter (Casiez et al., 2012) is a speed-adaptive low-pass filter
designed specifically for noisy interactive pointer signals.  It applies
strong smoothing when the signal is slow (reducing jitter) and light
smoothing when the signal moves fast (reducing lag).

Reference
---------
Géry Casiez, Nicolas Roussel, Daniel Vogel.
"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in
Interactive Systems."  *CHI 2012*.
https://cristal.univ-lille.fr/~casiez/1euro/

Parameters
----------
min_cutoff : float
    Minimum cutoff frequency (Hz).  Lower = more smoothing when still.
    Default 1.5.
beta : float
    Speed coefficient.  Higher = less lag during fast movements.
    Default 0.05.
d_cutoff : float
    Cutoff frequency for the derivative (speed) estimate.  Default 1.0.
"""

from __future__ import annotations

import math
import time
from typing import Tuple

from .base import BaseSmoother


def _smoothing_factor(te: float, cutoff: float) -> float:
    """Compute α from time-step *te* and cutoff frequency *cutoff*."""
    r = 2.0 * math.pi * cutoff * te
    return r / (r + 1.0)


def _exp_smooth(a: float, x: float, x_prev: float) -> float:
    return a * x + (1.0 - a) * x_prev


class _LowPassFilter:
    """Simple first-order low-pass (exponential smoothing)."""

    __slots__ = ("_x_prev", "_initialized")

    def __init__(self) -> None:
        self._x_prev: float = 0.0
        self._initialized: bool = False

    @property
    def value(self) -> float:
        return self._x_prev

    def step(self, x: float, alpha: float) -> float:
        if not self._initialized:
            self._x_prev = x
            self._initialized = True
        else:
            self._x_prev = _exp_smooth(alpha, x, self._x_prev)
        return self._x_prev

    def reset(self, x: float | None = None) -> None:
        self._initialized = x is not None
        if x is not None:
            self._x_prev = x


class _OneEuro1D:
    """1-Euro filter for a single scalar signal."""

    __slots__ = ("_min_cutoff", "_beta", "_d_cutoff", "_x_filt", "_dx_filt",
                 "_t_prev", "_initialized")

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_filt = _LowPassFilter()
        self._dx_filt = _LowPassFilter()
        self._t_prev: float = 0.0
        self._initialized: bool = False

    @property
    def min_cutoff(self) -> float:
        return self._min_cutoff

    @min_cutoff.setter
    def min_cutoff(self, value: float) -> None:
        self._min_cutoff = value

    def step(self, x: float, t: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._t_prev = t
            self._dx_filt.step(0.0, 1.0)
            return self._x_filt.step(x, 1.0)

        te = t - self._t_prev
        if te <= 0:
            te = 1e-6  # avoid division by zero on duplicate timestamps
        self._t_prev = t

        # ── derivative (speed) estimation ──────────────
        dx = (x - self._x_filt.value) / te
        a_d = _smoothing_factor(te, self._d_cutoff)
        edx = self._dx_filt.step(dx, a_d)

        # ── adaptive cutoff ────────────────────────────
        cutoff = self._min_cutoff + self._beta * abs(edx)

        # ── filtered position ──────────────────────────
        a = _smoothing_factor(te, cutoff)
        return self._x_filt.step(x, a)

    def reset(self) -> None:
        self._initialized = False
        self._x_filt.reset()
        self._dx_filt.reset()


class OneEuroSmoother(BaseSmoother):
    """Speed-adaptive 1-Euro smoother for 2-D gaze coordinates.

    Parameters
    ----------
    min_cutoff : float
        Jitter reduction.  Lower = smoother when still.  Default 1.5.
    beta : float
        Lag reduction.  Higher = faster response to movement.  Default 0.05.
    d_cutoff : float
        Derivative filter cutoff (Hz).  Usually 1.0.
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        super().__init__()
        self._fx = _OneEuro1D(min_cutoff, beta, d_cutoff)
        self._fy = _OneEuro1D(min_cutoff, beta, d_cutoff)

    @property
    def min_cutoff(self) -> float:
        return self._fx.min_cutoff

    @min_cutoff.setter
    def min_cutoff(self, value: float) -> None:
        self._fx.min_cutoff = value
        self._fy.min_cutoff = value

    def step(self, x: int, y: int) -> Tuple[int, int]:
        t = time.perf_counter()
        sx = self._fx.step(float(x), t)
        sy = self._fy.step(float(y), t)
        return int(round(sx)), int(round(sy))

    def reset(self) -> None:
        """Clear filter state for a fresh start."""
        self._fx.reset()
        self._fy.reset()
