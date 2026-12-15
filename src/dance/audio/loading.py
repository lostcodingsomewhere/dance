"""Read audio files one at a time.

Every audio file the app reads goes through :func:`load_audio`. It returns
exactly what ``librosa.load`` returns, but only one thread at a time is inside
the file-reading library.

Why: libsndfile's MP3 reader is not safe when two threads open a file at the
same moment. The process dies with a bus error (exit 138) inside
``sf_open -> mpeg_open -> mpeg_init``, with no Python exception to catch. The
pipeline runs several workers per stage and several stages at once, so two
opens do coincide, most often when a run starts. A killed run leaves its
tracks mid-stage. Numbers and the crash signature are in
``docs/troubleshooting.md`` ("Bus error when two workers open MP3s at once").

Only opening and decoding wait their turn. Mixing down to mono and resampling
run outside the lock, so workers still overlap on that part of a load.

``tests/test_audio_loading.py`` fails if code under ``src/dance`` reads an
audio file any other way.
"""

from __future__ import annotations

import os
import threading

import librosa
import numpy as np

# One reader at a time, process-wide. The API's worker threads and the
# pipeline's stage workers all share it.
_READ_LOCK = threading.Lock()

# ``librosa.load``'s default; named here because the resampling step below is
# librosa's own, done by hand so that it can run outside the lock.
_RESAMPLER = "soxr_hq"


def load_audio(
    path: str | os.PathLike[str],
    *,
    sr: int | None,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decode ``path`` exactly as ``librosa.load(path, sr=sr, mono=mono, ...)`` does.

    ``sr=None`` keeps the file's own sample rate. Returns ``(samples,
    sample_rate)``: float32, shaped ``(n,)`` for mono and ``(channels, n)``
    otherwise.
    """
    with _READ_LOCK:
        # No resampling and no mix-down here: this call only opens, decodes and
        # closes the file (through soundfile, or audioread where soundfile
        # cannot read the format).
        samples, native_rate = librosa.load(
            os.fspath(path), sr=None, mono=False, offset=offset, duration=duration
        )
    # The rest of librosa.load, in its order.
    if mono:
        samples = librosa.to_mono(samples)
    if sr is None:
        return samples, int(native_rate)
    resampled = librosa.resample(samples, orig_sr=native_rate, target_sr=sr, res_type=_RESAMPLER)
    return resampled, sr
