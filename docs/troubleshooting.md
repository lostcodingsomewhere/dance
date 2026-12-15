# Troubleshooting

Friction points you'll hit, in roughly the order you'll hit them. Start with `dance doctor` — a read-only check of DB migrations, ffmpeg, Live installs, AbletonOSC patches, model weights and the backend, each with a fix hint ([`cli.md`](cli.md#dance-doctor)).

## Model weights download on first run

The first time you run `dance process`, two model archives stream from Hugging Face / torch.hub:

- **Demucs** (`htdemucs_ft`, the `dance.config.Settings.demucs_model` default) — a bag of 4 specialist models, one checkpoint each, ~84 MB apiece (~337 MB total). Cached under `~/.cache/torch/hub/checkpoints/`.
- **CLAP** (`laion/clap-htsat-unfused`) — ~615 MB. Cached under `~/.cache/huggingface/hub/`.

`dance doctor` reports whether both are already cached (presence only — it never downloads).

On a slow connection the first track can take 5-10 minutes before any audio work happens. The log line `Loading CLAP model laion/clap-htsat-unfused on ...` (or `Loading Demucs model ...`) appears once per process — if those lines hang, the download is stuck. Bandwidth-limit your terminal, retry, or set `HF_HUB_OFFLINE=1` after a manual fetch.

If you've enabled the deep tagger (`DANCE_DEEP_TAGGER_ENABLED=true`), the first `dance tag --deep` call also pulls `Qwen/Qwen2-Audio-7B-Instruct` (~8 GB) to the same HF cache.

To pre-warm offline:

```bash
python -c "from transformers import ClapModel, ClapProcessor; ClapModel.from_pretrained('laion/clap-htsat-unfused'); ClapProcessor.from_pretrained('laion/clap-htsat-unfused')"
```

## MPS / Apple Silicon quirks

`pick_device("auto")` in `src/dance/pipeline/utils/device.py:10` prefers MPS on Apple Silicon. Both Demucs and CLAP load to MPS first; if the cast raises (`RuntimeError` or `NotImplementedError`, common for some HF ops), they fall back to CPU and log a warning:

```
WARNING  MPS load failed (...); falling back to CPU
```

Demucs also retries a failed *separation*: a Python-level `RuntimeError` from `apply_model` on MPS (e.g. `MPS backend out of memory`) is retried once on a separate CPU copy of the model (`Demucs failed on MPS (...); retrying once on CPU`). Only catchable errors get this — a native SIGBUS (next section) kills the process before Python sees it.

To verify what each stage chose, search the backend startup logs for `Loading CLAP model ... on mps` / `... on cpu` and `Loading Demucs model ... on mps`. There is no `dance llm-status` command — the logs are the source of truth.

To force CPU for a session:

```bash
DANCE_CLAP_DEVICE=cpu DANCE_DEMUCS_DEVICE=cpu dance process
```

The deep tagger's Qwen2-Audio is the most fragile on MPS — see `src/dance/llm/qwen_audio.py:144` for the special-case load order (CPU first, then `model.to("mps")`). If it crashes, fall back via `DANCE_DEEP_TAGGER_DEVICE=cpu`.

## Demucs separation crashes (SIGBUS / exit 138) on Python 3.14

**First check which crash it is.** Exit 138 has a second cause that has nothing to do with Demucs, MPS or Python 3.14: two workers opening MP3s at the same moment (next section, fixed in the code on 2026-12-14). The newest crash report in `~/Library/Logs/DiagnosticReports/Python-*.ips` tells the two apart. `separate` ran two workers that each opened an MP3, so some crashes filed under this heading may have been that one. That could not be checked: no crash report from those runs is left on the MacBook.

On this machine's off-spec **Python 3.14** venv, Demucs stem-separation can die with a **bus error (SIGBUS)** — the process exits with code **138** (128 + signal 10) and the track makes no progress (no stems produced, the run bounces straight to the next track or to an `error` state). This is a native crash in the torch/Demucs stack under the non-standard interpreter, not a bug in the pipeline code. Stems are written to hidden `.<kind>.*.partial.wav` temps and renamed into place only once all four are complete, so a crash never leaves a truncated `<kind>.wav` for Live to load; stranded temps are swept on the next separation of that track.

**Workaround — run separation on CPU:**

```bash
DANCE_DEMUCS_DEVICE=cpu dance process
```

CPU separation is slower (a few minutes per track instead of ~1–3) but stable — it sidesteps the MPS path that triggers the crash. Also:

- **Reduce concurrent load** — separate fewer tracks at a time (e.g. `dance process -n 1`) so you're not running multiple Demucs processes against memory pressure at once.
- **Make sure ffmpeg is installed** (`brew install ffmpeg`) — a missing/half-broken ffmpeg can surface as an abrupt native exit during decode rather than a clean error.

If you need MPS speed, the durable fix is to run the pipeline on a spec-compliant Python 3.10 interpreter (see the Python-3.14 memory note); CPU separation is the right move when you just need the run to finish.

## Bus error when two workers open MP3s at once (exit 138)

**Fixed in the code on 2026-12-14.** This section is here so the crash can be recognised if it comes back.

**What it looked like.** `dance reprocess --from detect_regions --all` died five seconds in with `Bus error: 10`, exit code 138, no Python traceback, and two songs left in `detecting_regions`. This was the MacBook: Python 3.13.3, `soundfile` 0.13.1 (which ships its own libsndfile 1.2.2 with mpg123 built in), librosa 0.11.0. Demucs and MPS were not running.

**The crash report** (`~/Library/Logs/DiagnosticReports/Python-<date>.ips`) tells it apart from the Demucs crash above:

- `EXC_BAD_ACCESS (SIGBUS)`. The crashed thread jumped to address `0x1` under `sf_open → psf_open_file → mpeg_open → mpeg_init`.
- A second thread was inside `sf_open → … → mpeg_init → INT123_frame_init_par → INT123_defdec` at the same moment.

**Cause.** libsndfile sets up a new mpg123 decoder for every MP3 it opens and takes no lock while doing it. Its own source has a `FIXME - Threading issues` note just above that code (`src/mpeg_decode.c`, `mpeg_decoder_init`). Two opens that overlap can kill the process. Which data the two threads fight over inside mpg123 was not pinned down. Every pipeline stage runs two workers and several stages run at once, so two `librosa.load` calls do land together, most easily right as a run starts.

**The fix.** Every read goes through `dance.audio.loading.load_audio`. It returns exactly what `librosa.load` returns and lets one thread at a time open and decode. See [`dev.md`](dev.md) "Reading audio files".

**Measured on the MacBook** with real MP3s from the library. Each trial is a fresh process. "Lined up" means a test shim held each thread just before its open and released two of them at the same instant.

| Test | Old code path | Through `load_audio` |
|---|---|---|
| Two threads open with bare `soundfile`, first opens of the process | 21 of 160 died | not applicable |
| The same after one earlier open in the process | 4 of 160 died | not applicable |
| Two threads each read one MP3 | 1 of 60 died | 0 of 150 died |
| Eight threads, 48 overlapping reads per trial | 2 of 60 died | 0 of 60 died |
| Two threads each read one MP3, opens lined up | 10 of 100 died | 0 of 100 died. The shim never got two opens to line up |
| An MP3 read and a WAV write (as `separate` saves stems), opens lined up | not applicable | 0 of 100 died, with the two opens lined up in all 100 |
| `dance reprocess --from detect_regions` on 40 songs, two workers, opens lined up | 2 of 10 runs died. The 8 that finished had 54 pairs of opens lined up | 0 of 10 runs died. All 390 MP3 opens happened alone. The last run's regions and pads were identical to the library's |
| Seven songs through all five stages (one from scratch, so Demucs and CLAP ran for real), opens lined up | died after 5 s, the one time it was run | finished. All 22 MP3 opens happened alone |
| `dance reprocess --from detect_regions --all`, 280 songs, two workers, nothing lined up | died after 5 s, the one time it was run | finished in 150 s with no errors (one worker took 232 to 236 s). Every table came out identical to the library's, all 6,975 pads included |

**Nothing else changed.** With the old code and the fixed code each run on the same 20 songs through all five stages, the two results are identical row for row: 100 analysis rows, 14,500 beats, 340 sections, 2,670 regions (pads included) and 99 embeddings, bit for bit. With Demucs' random shifts off (`DANCE_DEMUCS_SHIFTS=0`), the eight stem files of two songs were byte-identical between the two. What the lock costs is in [`dev.md`](dev.md) "Reading audio files".

**If exit 138 shows up again**

1. Open the newest `Python-*.ips` report. `sf_open` and `mpeg_init` in the crashed thread mean some code is reading audio without `load_audio`. Run `pytest tests/test_audio_loading.py`: it lists every direct read under `src/dance`. Frames in torch or Metal mean the Demucs crash above.
2. Run the same command again. Songs that were mid-stage are put back and picked up (checked on a crashed scratch copy).
3. A song that was mid-stage in two crashed runs, without getting through the stage in between, is set to `error` with "repeated native crash … (try DANCE_DEMUCS_DEVICE=cpu)". That message names Demucs whatever the stage was. Put such a song back with `dance reprocess --from <stage> --track-id <id> --include-errors`.

## "Another pipeline run is already in progress" (exit 75 / HTTP 409)

Only one dispatcher may run at a time: a second one would reset the first one's in-flight tracks, process them twice, and could wrongly flag them ERROR "repeated native crash". The message names the holder (pid, command, start time). Either wait for it, re-run with `--wait`, or stop the process it names. The API's "Process now" holds the lock for all of its passes, so a terminal `dance process` is refused until that job finishes.

`<data_dir>/dispatcher.lock` is never stale: it's an `flock`, which dies with its process, so there's nothing to delete after a crash. If the named pid isn't running, the lock is held by a child it handed it to (the API's `dance process` subprocess). Check with `lsof ~/.dance/dispatcher.lock`.

## OSC firewall on macOS

The first time the backend starts and the OSC listener binds to UDP `127.0.0.1:11001`, macOS may prompt:

> "Do you want the application 'python' to accept incoming network connections?"

Click **Allow**. If you missed the dialog or accidentally clicked Deny, open **System Settings -> Network -> Firewall -> Options** and remove the Python entry, then restart the backend to re-trigger the prompt. Loopback-only (`127.0.0.1`) traffic should not actually require permission, but in practice macOS sometimes blocks it anyway.

Symptom: the backend starts cleanly, `/api/v1/ableton/state` returns all `null`s, and AbletonOSC's status panel in Live shows no incoming/outgoing traffic. Check the firewall first.

## `spotdl` rate limiting / Spotify Web API restrictions (Nov 2024+)

`dance sync` uses spotDL, which calls Spotify's Web API to enumerate playlist tracks. It runs `spotdl sync --sync-without-deleting`: plain `spotdl sync` deletes the library file of every song that has left the playlist and renames files whose Spotify metadata changed, which orphans Track rows, stems and every `.als` that references the old absolute path. Two failure modes, in escalating severity:

**1. Shared-default-token hangs** (mild — fixable by registering your own app).

The spotDL default `client_id = 5f573c9620494bae87890c0f08a60293` is shared by every spotDL install in the world. Spotify rate-limits it aggressively. Symptom: `dance sync` runs for 30+ minutes with zero log output and 0.1% CPU — spotDL is hung waiting on retries that never succeed. `lsof -p <pid>` shows many TCP connections in `CLOSE_WAIT`.

Fix: create your own Spotify dev app (https://developer.spotify.com/dashboard) and put your `client_id` / `client_secret` in `~/.spotdl/config.json`. Restart sync.

**2. Spotify deprecated `/v1/playlists/{id}/tracks` for new apps (CATASTROPHIC — no fix within spotDL).**

On **2024-11-27** Spotify restricted dozens of Web API endpoints to apps with "Extended Quota Mode" approval. New apps are stuck in Development Mode by default and the following endpoints return **HTTP 403 Forbidden, reason: None** regardless of auth flow (client-credentials OR user-auth with `playlist-read-private` scope):

- `Get a Playlist's Items` (the one spotDL calls on every sync)
- `Get Recommendations`
- `Get Audio Features / Audio Analysis`
- `Get Featured Playlists`
- Related-Artists / category playlists / etc.

**What Spotify answered on 2026-11-24** with this repo's app credentials (Client Credentials flow), after its February 2026 Web API change:

| Request | Answer |
|---|---|
| `GET /search?type=track&limit=10` | 200. `limit=11` and above: 400 "Invalid limit" |
| `GET /tracks/{id}` | 200. Track objects no longer carry `popularity` or `preview_url` |
| `GET /tracks?ids=…` | 403 |
| `GET /playlists/{id}` | 200, without the song list |
| `GET /playlists/{id}/tracks` | 403 |
| `GET /playlists/{id}/items` | 401 "Valid user authentication required" |

The playlist read is now `/playlists/{id}/items`. Per Spotify's changelog it answers a user token only, and only for a playlist that user owns or collaborates on. The backend's playlist ingest calls it and needs `DANCE_SPOTIFY_USER_TOKEN` or a token pasted in the Pipeline form; that path has not been run against real Spotify with a user token. `spotdl save` (spotDL 4.5.0) still listed the configured playlist's 200 songs the same day, so `dance sync` can still read a playlist.

Extended Quota Mode requires a formal Spotify review with stated commercial intent. Hobbyist requests have been routinely rejected since the policy change. **There is currently no way to make a new spotDL install talk to a new Spotify dev app.**

Diagnostic: direct curl against the API isolates the block.

```bash
TOKEN=$(curl -sS -X POST "https://accounts.spotify.com/api/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=client_credentials" \
  -u "<your_id>:<your_secret>" | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# /playlists/{id}        -> HTTP 200 (works on new apps)
# /playlists/{id}/tracks -> HTTP 403 (broken on new apps since 2024-11-27, removed in February 2026)
curl -H "Authorization: Bearer $TOKEN" \
  "https://api.spotify.com/v1/playlists/<id>/tracks?limit=5"
```

**Workaround in this repo: bypass Spotify entirely.** There is no `dance ingest-csv` command — the CSV path lives in two places:

- **`python scripts/yt_dlp_csv_import.py`** — the CSV → yt-dlp downloader. Export the playlist to CSV via https://exportify.net (which uses an old grandfathered Spotify app and still works), then feed the CSV to this script for the actual audio download from YouTube Music. The library dir ends up populated the same way `dance sync` would have done, and the rest of the pipeline runs unchanged.
- **The companion app's Spotify/CSV ingest flow** — the same import surfaced in the UI.

Once the library dir is populated (by either path, or by dropping local files — see [below](#loading-audio-from-a-local-folder-no-spotify-needed)), run `dance process` (or the new **`dance ingest`** wrapper, which chains sync → process → tag → build-graph → export-als) to advance everything through the pipeline.

> ⚠️ **YouTube has its own anti-bot wall (2025-2026) — but it's solvable.** Confirmed working on 2026-05-16. All five pieces below are required; missing any one returns "Only storyboard images are available" or HTTP 403 from googlevideo.com.
>
> **One-time setup:**
>
> 1. Latest yt-dlp: `pip install -U yt-dlp` (needs 2026.03+).
> 2. Node.js on a brew-installed path (NOT just nvm — yt-dlp's PATH lookup at process-spawn time misses nvm dirs): `brew install node`.
> 3. EJS challenge solver: `pip install yt-dlp-ejs`.
> 4. bgutil PO Token plugin + server:
>    ```bash
>    pip install bgutil-ytdlp-pot-provider
>    docker run --name bgutil-provider -d --restart unless-stopped \
>      -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider:latest
>    # verify: curl http://127.0.0.1:4416/ping  →  {"server_uptime":...,"version":"1.3.1"}
>    ```
> 5. Be logged in to YouTube on Chrome (any profile works; pick the freshest).
>
> **The working command** — every flag is load-bearing:
>
> ```bash
> yt-dlp \
>   --cookies-from-browser "chrome:Profile 2" \
>   --js-runtimes node \
>   --ffmpeg-location ~/.spotdl/ffmpeg \
>   --extract-audio --audio-format mp3 --audio-quality 0 \
>   --postprocessor-args "ffmpeg:-b:a 320k" \
>   --no-playlist \
>   -o "/Users/arya/Music/DJ/library/%(uploader)s - %(title)s.%(ext)s" \
>   "ytsearch1:Artist Title"
> ```
>
> **The app and `scripts/yt_dlp_csv_import.py` do not use `ytsearch1`.** That took YouTube's top hit and, when the ±30 s filter rejected it, retried *unfiltered* — which is how the library got a 414 s `Cycles` for a 186 s track. Both now run a metadata-only `--flat-playlist -J ytsearch10:` search, score every result (`src/dance/spotify/matching.py`), drop anything outside max(30 s, 10 %) of the Spotify duration (12 min cap when it is unknown), any version the request does not name (live, cover, remix, slowed, VIP, preview, …) and any upload that does not credit the artists in its title or channel — none of these gates is relaxed on retry — download the best by video id, and verify the file (ffprobe length within max(10 s, 3.5 %) + full `ffmpeg -f null` decode) before it enters the library. The chosen YouTube URL + match score land in the file's comment tag and the job message. A row that fails with **`no candidate passed (best 0.71: <title> <dur>s — …)`** means nothing on YouTube matched well enough (the reason after the dash says which gate); that is deliberate — get that one from Beatport/Bandcamp. Knobs: `DANCE_DOWNLOAD_WORKERS` (simultaneous downloads across all ingest jobs, default 3) and `DANCE_AUDIO_FORMAT=m4a` (keep YouTube's AAC stream instead of re-encoding to MP3).
>
> **The one non-obvious flag is `--js-runtimes node`.** yt-dlp 2026 does NOT auto-discover JS runtimes — `YoutubeDL.py:876` only enables runtimes present in `params['js_runtimes']`, which defaults to empty. Without this flag, debug shows `JS runtimes: none` and `node (unavailable)` even when `node` is on PATH and `yt-dlp-ejs` is installed.
>
> **Verify the chain is healthy** — debug log should show:
>
> ```
> [debug] JS runtimes: node-X.Y.Z
> [debug] [youtube] [pot] PO Token Providers: bgutil:http-1.3.1 (external), ...
> [debug] [youtube] [jsc] JS Challenge Providers: ..., node, ...   ← no "(unavailable)" on node
> [youtube] [pot:bgutil:http] Generating a gvs PO Token for web_safari client via bgutil HTTP server
> [youtube] [jsc:node] Solving JS challenges using node
> ```
>
> YouTube rotates its anti-bot every few months. When it breaks: `pip install -U yt-dlp bgutil-ytdlp-pot-provider yt-dlp-ejs && docker pull brainicism/bgutil-ytdlp-pot-provider:latest && docker restart bgutil-provider`. For tracks you intend to mix repeatedly, buy them on Beatport / Bandcamp (stable + legal) — save yt-dlp for "fill out the long-tail library" use.

## Loading audio from a local folder (no Spotify needed)

For tracks you already own (purchased downloads, ripped CDs, existing library):

```bash
# Drop or symlink files into the library dir
ln -sf "/Users/arya/Music/Music/My Music/Daft Punk - One More Time.mp3" \
       "/Users/arya/Music/DJ/library/"

# Or, en masse:
cd "/Users/arya/Music/Music/My Music" && \
  find . -maxdepth 1 \( -name "*.mp3" -o -name "*.m4a" -o -name "*.flac" \) \
  -print0 | while IFS= read -r -d '' f; do
    ln -sf "$(pwd)/${f#./}" "/Users/arya/Music/DJ/library/${f#./}"
  done

# Now run the pipeline — dance process auto-ingests new files via dispatcher.ingest()
dance process
```

`IngestStage` (`src/dance/pipeline/stages/ingest.py`) is content-hash based (file size + first 1 MB + last 1 MB SHA256), so symlinks and renames don't cause duplicate rows. Files inside `library_dir` are tracked; files anywhere else are ignored.

## `Maximum allowed size exceeded` / `OverflowError` in librosa

You'll see scary stack traces during the first `analyze` or `analyze_stems` pass:

```
OverflowError: Maximum allowed size exceeded
  File ".../numba/core/typeinfer.py", ...
```

These are **Numba JIT compilation warnings, not errors**. librosa's first call into a Numba-accelerated function (`librosa.beat.beat_track`, etc.) triggers JIT compilation, and Numba's type inference logs spurious overflow attempts as it explores type promotions. The traces look identical to real exceptions.

The actual error (if any) appears **after** the JIT noise. If the stage's `Track.state` advances and `dance status` shows the count moving, the JIT noise was cosmetic — ignore it.

If you actually want to silence it: `export NUMBA_DISABLE_JIT=1`, but you'll lose ~5-10x throughput on the analyzers.

## Live "missing media" prompt when opening .als

The generated `.als` references stems by **absolute path** (`src/dance/als/writer.py` — `_add_file_ref`). Live shows a "Missing Media" dialog if any of those paths don't resolve.

Causes:

- You moved or renamed `stems_dir` between `dance export-als` and `open <file>.als`.
- You're opening the Set on a different machine than the one that generated it.
- The stems are on an external drive that's not mounted.

Fix: either re-run `dance export-als <track_id>` to regenerate with current paths, or let Live's "Locate Files" dialog hunt — it usually finds the files if the basename matches.

To audit a Set's referenced paths without opening Live:

```bash
gunzip -c "~/Music/Dance/Sets/Title - Artist.als" | grep -E '<Path Value=' | head
```

## Live rejects the .als entirely

If Live fails to load the Set (not "missing media" but a hard parse error), `src/dance/als/writer.py` is mis-injecting into the template (`src/dance/als/templates/blank_live12.xml`).

First rule out the wrong Live: Lite 12.0.2 and Standard 12.4 share a bundle id, so `open x.als` may have launched Lite, which is older than the template. Open it with `open -a "Ableton Live 12 Standard" x.als`; `dance doctor` lists every install.

What to do:

1. Capture the exact Live error — Live 12 typically gives a line and column in the decompressed XML.
2. Unzip and inspect:
   ```bash
   gunzip -c bad.als > bad.xml
   ```
3. Read the indicated line; cross-check against the bundled template for what shape Live expects. Common gotchas:
   - Class elements (e.g. `<TimeSignature>`, `<FollowAction>`) emitted as leaves with a `Value` attribute.
   - Duplicate Pointee IDs after a deepcopy that wasn't renumbered (`_renumber_pointees` in `writer.py`).
   - Tempo only written to `MainTrack/.../Tempo/Manual` — Live reads the `AutomationEnvelope FloatEvent` anchor in preference. Update both.
4. If you upgraded Live and the bundled Live-12.4 template no longer loads, save a fresh blank Set as `Untitled.als` from your version, then:
   ```bash
   gunzip -c ~/Desktop/Untitled.als > src/dance/als/templates/blank_live12.xml
   ```
   Then copy the new root attributes into `ABLETON_ROOT_ATTRS` in `writer.py` (`test_writer_emits_root_ableton_with_known_attrs` checks them) and add the new template SHA-256 + Live build to [`live-compat.md`](live-compat.md).

Tests (`tests/test_als_generator.py`) only validate well-formedness and shape — they cannot assert "Live will accept this." Only Live can.

## "track not found" / 404 on every API call

`get_session` in `src/dance/api/deps.py:37` reads `app.state.session_factory`. If the backend was started without the DB initialized (rare — `create_app` reads from `settings.db_url`), or if you pointed it at a different `DANCE_DATA_DIR` than `dance process` writes to, you'll see empty results everywhere.

Check the actual DB the backend is using by hitting `/api/v1/tracks?limit=1` and comparing with:

```bash
DANCE_LOG_LEVEL=DEBUG uvicorn dance.api:create_app --factory
# look for "create_engine sqlite:///..." in the logs
```

## 403 "Origin ... is not allowed" / "Host ... is not a loopback address"

The API's origin guard refused a browser request (see [`api.md`](api.md) "Origin guard and CORS"). The backend log names the setting to change. Usual causes: the companion runs on a port other than 5173/5174 (add it to `DANCE_API_ALLOWED_ORIGINS`), or you're reaching the backend by LAN IP or hostname (add it to `DANCE_API_ALLOWED_HOSTS`). The env value replaces the defaults, so list those too.

## Companion app shows blank "Now Playing"

`NowPlaying.tsx` currently keys off the most recent `SessionPlay` row (`companion-app/src/views/NowPlaying.tsx:21-24`). If you have no active DJ session, it'll be empty — start one via the Top Bar's "New Session" button or `POST /api/v1/sessions`.

Mapping a *Live-playing clip* back to a track requires a clip-to-track map the backend doesn't yet expose. See the inline comment at `NowPlaying.tsx:21` — this is a known Phase 2.4+ gap.

## WebSocket disconnects on every code change

Expected. Vite's HMR closes and reopens the page; `useAbletonState`'s shared socket reconnects with a 2 s backoff (`companion-app/src/lib/sharedSocket.ts`). If the reconnect never succeeds, the backend isn't running — check `http://127.0.0.1:8000/health`.
