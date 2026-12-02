"""Signal helpers for the Sendspin source role."""

from __future__ import annotations

import math

import numpy as np

# Source capture is fixed at 16-bit signed PCM (matches sounddevice int16 capture
# and keeps codec init simple). The server can still receive other depths from
# other source implementations.
_MAX_INT16 = 32767.0


def calc_level(pcm: bytes) -> float:
    """Return a normalized RMS level (0.0-1.0) for 16-bit interleaved PCM."""
    samples = np.frombuffer(pcm, dtype="<i2", count=len(pcm) // 2).astype(np.float64)
    if not samples.size:
        return 0.0
    return min(1.0, math.sqrt(np.dot(samples, samples) / samples.size) / _MAX_INT16)
