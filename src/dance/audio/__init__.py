"""Audio utilities for the Dance backend.

Exposes :func:`load_audio`, the one way the app reads an audio file (see
``dance.audio.loading`` for why there is only one), and the waveform-peak
computation the API uses to feed the companion app's waveform renderer. Audio
analysis lives in ``dance.pipeline.stages`` and isn't re-exported here.
"""

from dance.audio.loading import load_audio
from dance.audio.waveform import compute_peaks, get_or_compute_peaks

__all__ = ["compute_peaks", "get_or_compute_peaks", "load_audio"]
