# CLAUDE.md

Instructions for Claude Code working on this repo. Keep brief — the docs already cover detail.

## What this repo is

**Dance** — a stem-performance brain for **Ableton Live**. Spotify playlist → analyzed tracks with stems, cues, loops, tags, and graph edges → loaded into Ableton via generated `.als` files and an OSC bridge. A React companion app (in `companion-app/`) shows live recommendations during a set.

Three pieces:
1. **Python pipeline** (`src/dance/`) — Spotify ingest → analysis → stems → regions → embeddings → recommendation graph. SQLite is the source of truth.
2. **FastAPI backend** (`src/dance/api/`) — read-mostly REST + WebSocket for live Ableton state + OSC passthrough.
3. **React companion app** (`companion-app/`) — Vite + TS + Tailwind. Everything centers on **one surface**, the **plan grid** (`RoleColumnsGrid`): five role columns — Drums · Bass · Vocals · Melody · Song ("melody" is the `other` stem; "song" == the recommender's "mix") — each stacking the DJ's **queued plan picks on top** and **recommendations below**. The same grid renders in two modes. Three views: **Booth** (live performance: MasterStrip + TwoDeckStrip stacked-stem waveforms (one panel per deck, A/B) + Crossfader + BoothColumnHeaders + 8-column 2-deck SceneGrid mirror, shown one page of five scene rows at a time with a cue chip on each pad + CueStrip + the plan grid in `mode="live"` — recs tail what's playing in Ableton, each card has ⤒A/⤒B to load that pick onto a deck as five cue pads per column on the page in front of you), **Set** (the plan grid in `mode="plan"` — recs scored against the rest of the plan + the plan's journey, no deck-load), **Pipeline** (ingest/processing status; also library inventory via the Done-column filter). A **Set IS its plan**: a JSON `plan` column on `sets`, shape `{role: [track_id,...]}`; one `is_active` at a time. Build it by queuing per-role recs (＋) or via **⌘K** (which appends to the Song column, server-side merge). Hybrid **⌘K** palette combines fuzzy artist/title search with CLAP vibe results. The unified rec brain (`recommender/scoring.py` + `journey.py` + `structure.py`) powers all recs — trend-aware "journey" vibe, halftime-aware BPM, kick-density/presence/timbre, transition fit — scoped per role and re-scored against context (the active stem combo in Booth, the rest of the plan in Set). In the Booth a playing clip counts only while it is heard: track on, fader up, deck not fully behind the crossfader (one rule, `companion-app/src/lib/heard.ts`). See [`docs/dj_ux_flow.md`](docs/dj_ux_flow.md) for the full surfaces map.

Full architecture: [`docs/architecture.md`](docs/architecture.md). Repo layout: [`docs/dev.md`](docs/dev.md).

## Hardware context (the user owns this gear)

| | |
|---|---|
| Mac | Mac mini M4 (2024, 24 GB) since 2026-05-30. The MacBook Pro M2 Pro 14" (2023, 16 GB) before it is no longer used for dance |
| DAW | **Ableton Live Standard 12.4** — locked at this version for `.als` template compatibility |
| Controller | Akai APC40 mk2 (only MIDI device) |
| Audio interface | Focusrite Scarlett 4i4 4th gen — outs 1/2 = master to speakers, outs 3/4 = cue bus to headphones (swapped in from a 2i2 on 2026-05-18) |
| Speakers | Edifier R1700BT |
| Headphones | Bose wired (DJ headphones deferred) |

The `.als` template (`src/dance/als/templates/blank_live12.xml`) was generated from this specific user's Live 12.4 install. If they upgrade Live, the template needs refreshing — see [`docs/troubleshooting.md`](docs/troubleshooting.md) under "Live rejects the .als entirely".

Full hardware rationale: [`HARDWARE.md`](HARDWARE.md). Receipt: [`ORDER.md`](ORDER.md).

## Workflow rules (from user memory)

These come from the user's persistent memory — they apply project-wide.

1. **Propose-then-implement for schema / architecture work.** Before writing code that changes the SQLAlchemy models, the Stage protocol, the `.als` writer's emission shape, the OSC message contract, or the API schemas: write a short markdown proposal under `docs/proposals/` that surfaces decisions (alternatives, trade-offs, migration cost). Wait for explicit "go ahead" before implementing. Trivial fixes, new endpoints that follow existing patterns, and new pipeline stages that don't touch the protocol can proceed without a proposal.
2. **Real-data verification before claiming done.** Mocked tests pass while third-party APIs drift silently. Before reporting "phase complete" on anything that touches Spotify, Demucs, CLAP, AbletonOSC, or Live's `.als` loader: actually run it end-to-end on a real track with real model weights, then report what happened.
3. **Ableton-first.** When the audio engine and the analyzer disagree on truth (BPM, key, region boundaries), Ableton's interpretation wins — that's what the user hears. Persist the analyzer value but surface it as a hint, not an authority.
4. **Stems are first-class.** Every per-track field has a per-stem analog where it makes sense (RMS, presence, BPM-coherence, embedding). Don't add features that only work on the full mix.

## Code conventions

- **Python 3.10+**, target `py310`. Ruff line length 100, rules `E F I N W UP` minus `E501`. mypy strict-ish (`warn_return_any`, `warn_unused_ignores`).
- **Pre-commit** (no hook installed; run manually):
  ```bash
  ruff check src/dance tests && mypy src/dance && pytest -q
  ```
  - **ruff is pinned to `>=0.12,<0.13`** in `pyproject.toml` for reproducibility.
    If your venv has a newer ruff (e.g. the off-spec Python 3.14 venv ships 0.15),
    `pip install 'ruff>=0.12,<0.13'` first.
  - **The tree is NOT ruff-clean** — ~145 pre-existing lint findings
    (UP035/UP045/I001/F401…) exist at every ruff version, and the gate was never
    actually enforced. So **scope ruff to the files you changed**, e.g.
    `ruff check <your files>`, not `ruff check src/dance tests` (which dumps ~145
    unrelated errors). Cleaning the whole tree is a separate, deliberate task.
  - **Do NOT run `ruff format` wholesale** (`ruff format src/dance tests`). This
    code was hand-formatted and never `ruff format`-ed — *any* ruff version
    rewrites dozens of files. Format only files you changed; prefer
    `ruff format --check <file>` to inspect before writing.
- **Tests use synthetic audio.** `tests/audio_fixtures.py:24` — no real audio files in the repo, no downloads in CI. See [`docs/dev.md`](docs/dev.md) "Synthetic audio fixture".
- **One file per pipeline stage.** `src/dance/pipeline/stages/<name>.py`. The dispatcher auto-discovers via `_register_default_stages()`. Pattern: [`docs/dev.md`](docs/dev.md) "Adding a new pipeline stage".
- **One file per API resource.** `src/dance/api/routers/<resource>.py`. Pattern: [`docs/dev.md`](docs/dev.md) "Adding a new API endpoint".
- **SQLAlchemy models live in one file by design** — `src/dance/core/database.py`. Don't split.
- **Schema changes go through Alembic.** Two partial-unique indexes for `audio_analysis` are created via raw DDL in `init_db()` because SQLAlchemy can't model `UNIQUE ... WHERE` portably — autogenerate won't see them.

## When the user says X, do Y

| User says | What to do |
|---|---|
| "let's DJ" / "load this playlist" | `dance config --spotify-playlist <url>` → `dance run --once` → `dance build-graph` → `dance export-als --all`. See [`LEARNING.md`](LEARNING.md) for the full runbook. Note: an exported `.als` is opened in Live **only to load the deck columns** — stems are then **live-loaded through the app** (⌘K / rec promote → OSC). The `.als` clips themselves are not library-linked by design; see [`docs/proposals/als-deck-name-prefix-mismatch.md`](docs/proposals/als-deck-name-prefix-mismatch.md). |
| "the als is broken" / "Live won't open the set" | `dance doctor` first — Live 12 Lite shares Standard's bundle id, so bare `open x.als` can launch the wrong Live; use `open -a "Ableton Live 12 Standard"`. Then [`docs/troubleshooting.md`](docs/troubleshooting.md) "Live rejects the .als entirely". Don't refactor `writer.py` from scratch — it's template-based on purpose. |
| "is my setup OK?" / "the crossfader does nothing" / "something's off after a pull" | `dance doctor` (read-only; exit 1 on any fail): DB migration state, ffmpeg, Live installs vs the `.als` template, missing AbletonOSC handlers, model weights, backend. Each line has a fix hint. Never auto-fixes. |
| "let's practice" / "teach me the APC40" / "what do I do on the rig?" | The practice ladder: twelve graded lessons on a pretend rig at `http://localhost:5173/course/practice.html` (source in `docs/course/`; the copy in `companion-app/public/course/` must match it, see [`docs/dev.md`](docs/dev.md)). On the real rig: [`docs/session-1.md`](docs/session-1.md). Progress is the ladder table in [`LEARNING.md`](LEARNING.md). What the rig is missing, and the decisions waiting on the user: [`docs/proposals/apc40-practice-and-rig-gaps.md`](docs/proposals/apc40-practice-and-rig-gaps.md). |
| "let's tag tracks" | `dance tag` (CLAP zero-shot, fast) or `dance tag --deep` (Qwen2-Audio, 10–30 s/track). See [`docs/tagging.md`](docs/tagging.md). |
| "let's plan a set" / "make a set" | Open the companion app → **Set** view → create a set → queue picks per role from the recs (＋ on a card) or via ⌘K (appends to the Song column). The plan IS the set (JSON `plan` on `sets`); recs are scored against the rest of the plan + the plan's journey. **Versions** on a queued song in the Song column lists its other versions on Spotify; **Get** downloads one and queues it after the song. **Open in Live** in the Set view's header writes the plan as a new Live Set file and opens it in Live Standard. The same grid drives the Booth in `mode="live"`. |
| "recs seem off" / "tune the rec scoring" | Scoring lives in the unified brain — [`src/dance/recommender/scoring.py`](src/dance/recommender/scoring.py) (+ [`journey.py`](src/dance/recommender/journey.py) for trend/vibe, [`structure.py`](src/dance/recommender/structure.py) for transition fit). Run a real-set check before changing. (`recommender/tail.py` + `/sets/{id}/tail-recs` are legacy — not used by the UI.) |
| "the model isn't downloading" / "MPS crashed" | See [`docs/troubleshooting.md`](docs/troubleshooting.md). MPS fallback is automatic. |
| "show me what's running" | Backend: `curl http://127.0.0.1:8000/health`. UI: open `http://localhost:5173`. OSC: AbletonOSC status panel in Live. |

## Don't

- **Don't commit secrets.** `~/.dance/.env` is OUT of repo; it has DANCE_* config that may include private playlist URLs.
- **Don't move stems after generating a `.als`.** Live references stems by absolute path. Move → "Missing Media" dialog. Regenerate the `.als` after a move.
- **Don't bypass the `als_output_dir` safety guard.** `out_path` must resolve inside `settings.als_output_dir`. The API endpoint relies on this — see `src/dance/als/generator.py` → `AlsOutsideDirError`.
- **Don't run or mutate pipeline state outside the dispatcher lock.** `<data_dir>/dispatcher.lock` (`src/dance/pipeline/dispatcher_lock.py`) serializes every dispatcher, terminal and API; a second run would reset the first one's in-flight tracks. New commands that change track states take it via `cli._pipeline_lock`. Exit 75 / HTTP 409 = another run holds it.
- **Don't read audio files with `librosa.load` or `soundfile` directly.** Use `dance.audio.loading.load_audio`: same samples, one reader at a time. Two threads opening MP3s at the same moment kill the process with a bus error (exit 138, no Python exception). `tests/test_audio_loading.py` fails on a direct read; see [`docs/dev.md`](docs/dev.md) "Reading audio files".
- **Don't change `.als` writer emission without re-verifying in Live.** Tests only assert XML shape, not "Live will accept this." Generate a fresh `.als`, open it in Live Standard, confirm the 10 deck tracks load + audio plays + tempo correct, and log it in [`docs/live-compat.md`](docs/live-compat.md).
- **Don't add Bluetooth / network audio paths.** Wired-only is a locked decision (see [`HARDWARE.md`](HARDWARE.md)).
- **Don't reintroduce Traktor.** The repo pivoted away from Traktor explicitly. Stem-in-Ableton is the locked architecture.

## Quick-reference

```bash
# Setup
source .venv/bin/activate
pip install -e ".[dev]"

# Pipeline
dance status                              # what state are tracks in
dance sync                                # download from configured playlist
dance process [-n 5] [--skip-stems]       # advance tracks through stages
dance tag [--deep]                        # CLAP zero-shot or Qwen2-Audio
dance embed [--all]                       # re-embed tracks on an old CLAP scheme
dance build-graph                         # build recommendation edges
dance export-als <id> | --all             # generate Live Set(s)
dance export-set [set_id]                 # a set's whole plan as one Live Set, in pages of five pads
dance doctor [--json]                     # read-only health check (DB, ffmpeg, Live, AbletonOSC)

# Servers
uvicorn dance.api:create_app --factory --host 127.0.0.1 --port 8000
(cd companion-app && npm run dev)         # http://localhost:5173

# Tests
pytest                                    # ~2 min, 500+ tests, synthetic audio
```

Everything else in [`README.md`](README.md) and `docs/`.
