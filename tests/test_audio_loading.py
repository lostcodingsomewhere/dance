"""``dance.audio.loading.load_audio``: same samples as ``librosa.load``, one reader at a time.

Why the rule exists: two threads opening an MP3 at the same moment can kill
the process inside libsndfile (bus error, exit 138). That crash cannot be
reproduced safely inside a test process, so these tests pin the three things
that prevent it: the loader returns what ``librosa.load`` returns, only one
thread is ever inside the file reader, and nothing else under ``src/dance``
reads audio files.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf

import dance
from dance.audio import loading
from dance.audio.loading import load_audio
from tests.audio_fixtures import SR, TrackSpec, hat_layer, kick_layer, synth_track

# The settings the app's callers use, plus the edges of each argument.
LOAD_SETTINGS = [
    pytest.param(dict(sr=44100, mono=True), id="analyze and detect_regions"),
    pytest.param(dict(sr=22050, mono=True), id="analyze_stems"),
    pytest.param(dict(sr=48000, mono=True), id="embed"),
    pytest.param(dict(sr=44100, mono=False), id="separate"),
    pytest.param(dict(sr=None, mono=True), id="waveform"),
    pytest.param(dict(sr=16000, mono=True, duration=1.5), id="deep tagger"),
    pytest.param(dict(sr=22050, mono=True, offset=0.5, duration=1.0), id="version match"),
    pytest.param(dict(sr=None, mono=False), id="as stored"),
]


def _stereo() -> np.ndarray:
    """Two different channels, so that mixing down to mono changes the samples."""
    spec = TrackSpec(bars=2)
    return np.stack([synth_track(spec), kick_layer(spec) + hat_layer(spec)], axis=1).astype(
        np.float32
    )


@pytest.fixture(scope="module")
def audio_files(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("audio_loading")
    stereo = _stereo()
    files = {"stereo wav": folder / "stereo.wav", "mono wav": folder / "mono.wav"}
    sf.write(str(files["stereo wav"]), stereo, SR, subtype="PCM_16")
    sf.write(str(files["mono wav"]), stereo[:, 0], SR, subtype="PCM_16")
    files["flac"] = folder / "stereo.flac"
    sf.write(str(files["flac"]), stereo, SR, format="FLAC", subtype="PCM_16")
    if "MP3" in sf.available_formats():
        files["mp3"] = folder / "stereo.mp3"
        sf.write(str(files["mp3"]), stereo, SR, format="MP3")
    return files


@pytest.mark.parametrize("kind", ["stereo wav", "mono wav", "flac", "mp3"])
@pytest.mark.parametrize("settings", LOAD_SETTINGS)
def test_returns_exactly_what_librosa_load_returns(audio_files, kind, settings):
    if kind not in audio_files:
        pytest.skip("this libsndfile build cannot write MP3")
    path = audio_files[kind]

    expected, expected_rate = librosa.load(str(path), **settings)
    samples, rate = load_audio(path, **settings)

    assert np.array_equal(samples, expected)
    assert samples.dtype == expected.dtype
    assert samples.shape == expected.shape
    assert rate == expected_rate
    assert type(rate) is int


def test_takes_a_plain_string_path_too(audio_files):
    from_path, _ = load_audio(audio_files["stereo wav"], sr=None)
    from_string, _ = load_audio(str(audio_files["stereo wav"]), sr=None)

    assert np.array_equal(from_path, from_string)


class _ReaderThatCountsWhoIsInside:
    """Stands in for ``librosa.load`` and records how many threads are in it at once."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.inside = 0
        self.most_inside = 0
        self.calls = 0

    def __call__(self, path, **kwargs):
        with self._guard:
            self.inside += 1
            self.calls += 1
            self.most_inside = max(self.most_inside, self.inside)
        time.sleep(0.02)  # long enough that unguarded callers are certain to overlap
        with self._guard:
            self.inside -= 1
        return np.zeros(8, dtype=np.float32), SR


def _from_eight_threads_at_once(call) -> None:
    start = threading.Barrier(8)

    def run() -> None:
        start.wait()
        call()

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_only_one_thread_is_inside_the_file_reader_at_a_time(monkeypatch):
    # First, show that this check can see an overlap: called directly, the
    # stand-in reader does have several threads inside it at once.
    unguarded = _ReaderThatCountsWhoIsInside()
    _from_eight_threads_at_once(lambda: unguarded("song.mp3"))
    assert unguarded.most_inside > 1

    reader = _ReaderThatCountsWhoIsInside()
    monkeypatch.setattr(loading.librosa, "load", reader)

    _from_eight_threads_at_once(lambda: load_audio("song.mp3", sr=None))

    assert reader.calls == 8
    assert reader.most_inside == 1


def test_mixing_down_and_resampling_do_not_hold_the_lock(audio_files, monkeypatch):
    lock_held_during: dict[str, bool] = {}

    def watching(name: str, real):
        def step(*args, **kwargs):
            lock_held_during[name] = loading._READ_LOCK.locked()
            return real(*args, **kwargs)

        return step

    monkeypatch.setattr(loading.librosa, "load", watching("read", librosa.load))
    monkeypatch.setattr(loading.librosa, "to_mono", watching("mix down", librosa.to_mono))
    monkeypatch.setattr(loading.librosa, "resample", watching("resample", librosa.resample))

    load_audio(audio_files["stereo wav"], sr=22050, mono=True)

    assert lock_held_during == {"read": True, "mix down": False, "resample": False}
    assert not loading._READ_LOCK.locked()


@pytest.mark.filterwarnings("ignore")  # librosa announces its second decoder on the way
def test_the_lock_is_released_when_a_file_cannot_be_read(tmp_path):
    # Which error comes back depends on the decoders installed, so any will do.
    with pytest.raises(Exception):
        load_audio(tmp_path / "no_such_file.wav", sr=None)

    assert not loading._READ_LOCK.locked()


# Calls that open an audio file for reading, by the package they belong to.
# Writing (``sf.write``) is not in the list: the crash is in the MP3 reader.
_READERS = {
    "librosa": {"load", "stream", "get_duration", "get_samplerate"},
    "soundfile": {"read", "info", "blocks", "SoundFile"},
    "audioread": {"audio_open"},
    "torchaudio": {"load", "info"},
}


def _audio_file_reads(source: str) -> list[tuple[int, str]]:
    """Every call in ``source`` that opens an audio file, as ``(line, "package.call")``.

    Follows the file's own imports, so ``import soundfile as sf``, ``from librosa
    import load`` and ``librosa.core.load`` are all recognised.
    """
    tree = ast.parse(source)
    packages: dict[str, str] = {}  # local name -> package, e.g. "sf" -> "soundfile"
    readers: dict[str, tuple[str, str]] = {}  # local name -> (package, call)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                package = name.name.split(".")[0]
                if package in _READERS:
                    packages[name.asname or package] = package
        elif isinstance(node, ast.ImportFrom) and node.module:
            package = node.module.split(".")[0]
            for name in node.names:
                if name.name in _READERS.get(package, ()):
                    readers[name.asname or name.name] = (package, name.name)

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        if isinstance(called, ast.Attribute):
            owner = called.value
            while isinstance(owner, ast.Attribute):  # librosa.core.load
                owner = owner.value
            if not isinstance(owner, ast.Name) or owner.id not in packages:
                continue
            package, call = packages[owner.id], called.attr
            if call not in _READERS[package]:
                continue
        elif isinstance(called, ast.Name) and called.id in readers:
            package, call = readers[called.id]
        else:
            continue
        # librosa.get_duration(y=samples) works on samples already in memory.
        if call == "get_duration" and not any(
            keyword.arg in ("path", "filename") for keyword in node.keywords
        ):
            continue
        found.append((node.lineno, f"{package}.{call}"))
    return found


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import librosa\ny, sr = librosa.load('a.mp3')\n", [(2, "librosa.load")]),
        ("import librosa\ny, sr = librosa.core.load('a.mp3')\n", [(2, "librosa.load")]),
        ("import librosa.core as lc\ny, sr = lc.load('a.mp3')\n", [(2, "librosa.load")]),
        ("from librosa import load\ny, sr = load('a.mp3')\n", [(2, "librosa.load")]),
        ("from librosa import load as read_it\nread_it('a.mp3')\n", [(2, "librosa.load")]),
        ("import soundfile as snd\nsnd.read('a.wav')\n", [(2, "soundfile.read")]),
        (
            "import soundfile as sf\nwith sf.SoundFile(p) as f:\n    pass\n",
            [(2, "soundfile.SoundFile")],
        ),
        (
            "def f(p):\n    import soundfile\n    return soundfile.info(p)\n",
            [(3, "soundfile.info")],
        ),
        ("import librosa\nd = librosa.get_duration(path=p)\n", [(2, "librosa.get_duration")]),
        # Not reads of an audio file:
        ("import librosa\nd = librosa.get_duration(y=y, sr=sr)\n", []),
        ("import soundfile as sf\nsf.write('a.wav', y, 44100)\n", []),
        ("import librosa\nc = librosa.feature.chroma_cqt(y=y, sr=sr)\n", []),
        ("from dance.audio.loading import load_audio\ny, sr = load_audio(p, sr=None)\n", []),
        ("import json\nwith open(p) as f:\n    data = json.load(f)\n", []),
    ],
)
def test_the_scan_recognises_direct_reads(source, expected):
    assert _audio_file_reads(source) == expected


def test_nothing_else_in_src_reads_audio_files():
    package = Path(dance.__file__).parent
    the_loader = package / "audio" / "loading.py"
    direct_reads = [
        f"{path.relative_to(package)}:{line} calls {call}"
        for path in sorted(package.rglob("*.py"))
        if path != the_loader
        for line, call in _audio_file_reads(path.read_text(encoding="utf-8"))
    ]

    assert direct_reads == [], (
        "Read audio files with dance.audio.loading.load_audio. Two threads opening "
        "MP3s at the same moment can crash the process (see docs/troubleshooting.md)."
    )
