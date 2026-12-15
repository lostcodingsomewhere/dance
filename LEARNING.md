# Learning journal

Where you (arya) track the DJing-with-stems learning curve, and where Claude looks to understand "where am I?" between sessions.

Update freely — keep entries dated, keep them short, keep the *what surprised me* honest. Future you (and future Claude) will thank present you.

---

## How to actually get there (the approach, not the tooling)

The build keeps growing; the playing doesn't. Four corrections, in priority order:

1. **Pick a real gig date 4–6 weeks out — now — and make it the forcing function.** Invert the self-graded "5 consecutive recorded sets you'd play for a stranger" trigger (Phase 5 below): that bar is infinitely deferrable because *you* grade it. A booked date you can't move grades it for you. House party, a friend's birthday, a bar's open-decks night — anything with a date and other humans. Work backward from it.
2. **Tools freeze: no new app features until first play-out.** The companion app and pipeline are good enough to DJ on. Every new feature is procrastination dressed as progress. Until you've played out once, the only code changes allowed are *bug fixes that block playing* — nothing additive. After the gig, reassess.
3. **Record-and-listen is a per-session ritual, not a Phase-4 gate.** Don't wait until "Phase 4: 15-min recorded set" to start recording. Record *every* session from today and listen back to at least part of it. In the bedroom phase you have no crowd, so the recording is your only honest feedback signal. Make it a habit before it's a milestone.
4. **Check Phase 0 off first.** Before anything clever: open a generated `.als`, hit play, and confirm sound comes out of the Edifiers and the Bose cues independently. "Hear sound out of the speakers" is the gate everything else stands on — don't assume it; verify it at the start of the next session and tick the box.

> **2026-12-14:** the freeze (2) was lifted once, on request, for a practice page:
> twelve short lessons on a pretend rig at `/course/practice.html`. It is practice,
> not a feature of the app, and it does not replace the rig. The rest of the plan in
> [`docs/proposals/apc40-practice-and-rig-gaps.md`](docs/proposals/apc40-practice-and-rig-gaps.md)
> keeps to the freeze: two fixes that block playing (the headphone cue, faders the
> app cannot see), one missing move (a filter), and everything else after the first
> play-out. The fader fix was built the same day, and the effect buttons that could
> never work were removed. The headphone cue and the filter wait for the rig.

---

## The runbook (start here every session)

### First-time setup (one-off)

```bash
# Hardware (current rig — Scarlett 4i4 4th gen, 4 outs):
#   1. Plug Scarlett 4i4 into Mac (USB-C). Mac picks it as default audio out.
#   2. Plug APC40 mk2 into Mac (USB-C). Ableton sees it as a Control Surface.
#   3. Speakers: Scarlett outs 1/2 (TRS, back) → Hosa CPR-203 → Edifier RCA.
#   4. Cue: Scarlett outs 3/4 (or the front headphone jack assigned to mirror
#      3/4 via Focusrite Control) → GPM-103 adapter → Bose.
#      Front Phones knob ~9 o'clock to start. Direct Monitor disabled.
#
# Ableton:
#   Preferences → Audio → Driver: CoreAudio,
#     Audio Input: Scarlett 4i4 USB, Audio Output: Scarlett 4i4 USB.
#   Preferences → Audio → Output Config: enable both 1/2 and 3/4.
#   Mixer: set Master → Audio To: 1/2. Set Cue Out: 3/4. Click Solo button →
#     "Cue" mode (toggles between Solo-in-Place and PFL/Cue). With Cue mode
#     on, a soloed track routes to 3/4 (headphones) instead of muting the
#     rest of the mix.
#     NOT one-off: Live saves these two in the Set, and every Set the app
#     writes comes up with Cue Out on 1/2 and Solo-in-Place (read from the
#     template, 2026-12-14). Redo both after every "Open in Live".
#   Preferences → Link, Tempo & MIDI → Control Surface row: Akai APC40 mkII
#     (Input/Output: APC40 mkII).
#
# Dance:
source .venv/bin/activate
dance config --show               # confirms playlist URL, dirs, db
```

> **Independent cue is live:** with the 4i4, soloing a deck or clip in Live
> routes audio to the Bose only — the Edifiers keep playing the master
> untouched. This is the foundation for "preview a candidate before
> committing to the master" workflows in the companion app.

### Every-session runbook ("I want to DJ now")

```bash
# 1. Confirm pipeline state
dance status

# 2. If new tracks were added to the playlist:
dance run --once                  # sync + process (auto-advances all stages)

# 3. After process finishes:
dance tag                         # CLAP zero-shot tags (~50 ms/track)
dance build-graph                 # rebuilds track_edges (recommendations)

# 4. Spin up the companion app (two terminals)
uvicorn dance.api:create_app --factory --host 127.0.0.1 --port 8000
cd companion-app && npm run dev   # http://localhost:5173

# 5. Plan, then open the plan in Live
#    Set view → queue songs in the Song column (⌘K) → "Open in Live".
#    (Terminal: `dance export-set`.) Live opens one Set for the whole plan:
#    ten tracks, songs 1 and 2 on page 1 (Deck A = columns 1-4, Deck B = 5-8),
#    songs 3 and 4 on page 2, five pads per stem: intro, build-up, drop,
#    breakdown, last drop. These clips ARE linked to the library; the Booth
#    reads them when the Set opens.
# → On Live's Main track: Cue Out 3/4, Solo switch on Cue. Every new Set.
# → Play from the APC40. Load more songs mid-set from the Booth (⤒A / ⤒B or ⌘K):
#   they land as five pads per stem on the page in front of you.
#
# (`dance export-als` still writes one Set per track. Those are columns-only:
#  open one to get the ten deck tracks, then load through the app. See
#  docs/proposals/als-deck-name-prefix-mismatch.md.)
```

### Shutting down

```bash
# Ctrl-C the uvicorn and `npm run dev` terminals. Nothing else holds state.
# Live's "Save Live Set As..." → keep your performance .als somewhere outside ~/Music/Dance/Sets/
# (Anything inside ~/Music/Dance/Sets/ may be overwritten by the next export-als --all.)
```

---

## Where I am in the learning curve

Edit this table as you go. Targets are soft.

> **Start here: [`docs/session-1.md`](docs/session-1.md)** — a 90-minute script:
> rig on, a practice Set open, the rig's unchecked parts checked, and the first
> four lessons played from the APC40. Recut 2026-12-14.

**The ladder** (2026-12-14; it replaces the old Phase 1 to 4 rows). Twelve lessons
at `http://localhost:5173/course/practice.html`. Each one goes: watch it, do it with
the guides on, do it with the guides off, then do it on the rig. The page keeps the
first two ticks itself; **"On the rig" is the column that counts**, and only you can
tick it. Each lesson's "Then on the rig" card says when it is passed.

| | Lesson | Guides off | On the rig | Notes |
|---|---|---|---|---|
| 0 | Rig works at all: sound from the Edifiers, Bose cues on their own | n/a | ⬜ | `docs/session-1.md` Parts 1 and 2. Never done. |
| 1 | Make sound | ⬜ | ⬜ | |
| 2 | Land on the one | ⬜ | ⬜ | |
| 3 | Your own breakdown | ⬜ | ⬜ | |
| 4 | Re-edit one song | ⬜ | ⬜ | Session 1 ends here. |
| 5 | Add a deck | ⬜ | ⬜ | Needs an original and its remix on one page. |
| 6 | Bass swap in a long blend | ⬜ | ⬜ | |
| 7 | One vocal over the other groove | ⬜ | ⬜ | |
| 8 | Cue first | ⬜ | ⬜ | Needs Cue Out 3/4 and the Cue switch. |
| 9 | Hand over in the breakdown | ⬜ | ⬜ | |
| 10 | Rescue | ⬜ | ⬜ | |
| 11 | Three songs, one take | ⬜ | ⬜ | |
| 12 | Twenty minutes on the rig, recorded, sent to a friend | n/a | ⬜ | |
| | First gig | | ⬜ | The date in "How to actually get there", point 1. |

**A session:** 10 minutes on the page with the guides off, 20 on the rig on the same
lesson, record it, listen to two minutes of it the next day. At three sessions a
week, give each group a week: 1 to 4 (one song), 5 to 7 (two decks, one family of
songs), 8 to 10 (strangers, headphones, rescue), 11 and 12 (a short set).

---

## Open questions (let Claude answer next session)

- **Three decisions are waiting** in [`docs/proposals/apc40-practice-and-rig-gaps.md`](docs/proposals/apc40-practice-and-rig-gaps.md) ("Decisions for you"): the headphone cue in every new Set, where the filter's knob lives, and what waits until after the first play-out. The other two were answered and built on 2026-12-14: the dead FX buttons are gone, and the app follows faders and Track Activators.
- Does CLAP-based "Up Next" actually feel right, or does it surface harmonically-wrong picks? → If wrong, tune `recommender/graph_builder.py` weights, or add Camelot-wheel hard constraint.
- Should the APC40's left-hand fader bank map to stem volumes (current plan) or to send levels for FX (alternative)? → Decide after 4 sessions.
- Do exported `.als` files need device chains pre-loaded (EQ8, Glue Compressor) or is the click-and-drag template approach fine? → Try both, pick the friction-lower one.
- What's the right way to "promote a recorded set into a permanent Live project"? → Write a script that copies the `.als`, freezes clips, flattens to arrangement?

---

## Session log

Append to the top. Use this template:

```
### YYYY-MM-DD — short title
**Played:** N tracks / M minutes / "first time trying X"
**Worked:** what felt good
**Broke:** what surprised me / what didn't work
**Next time:** one thing to try
```

### 2026-12-14 — The MacBook's library was re-analysed: tempo counts about twice as much in the Song column's recs (no DJing, no rig)

**Played:** Nothing. On the MacBook, with no APC40 and no Scarlett. No audio was
played and Live was not used.
**Worked:**
- **BPM confidence is current on the MacBook.** `dance reprocess --from analyze
  --all --skip-embeddings` re-analysed all 280 songs in 22 minutes with no errors.
  The song-level value went up on 269 songs and down on none: from 0.40 to 0.79 on
  average, and the 229 songs below 0.5 became 20. The backup from before is
  `~/.dance/backups/dance.db.pre-reprocess-analysis.2026-12-14`.
- **It changes the Song column's recs and no other column's.** The recommender
  multiplies a candidate's tempo score by this value. Only the Song column reads
  the song-level one; Drums, Bass, Vocals and Melody read each stem's own, which
  was already current. Tried on 24 seed songs, before and after: about 2 of the
  Song column's top 8 change per seed, and its picks sit closer to the seed's
  tempo (7.5 BPM away on average before, 6.8 after). The other four columns gave
  the same lists.
- Everything else came out as it was: keys, beats, sections, pad positions,
  embeddings, tags, the graph. No stems were separated again. The run was
  rehearsed on a scratch copy first, and the library ended up identical to the
  rehearsal's result.
**Broke / not known yet:**
- **The tempo analyzer does not repeat itself exactly.** For a few songs the BPM
  it gives depends on what the same process analysed before: "Tres Hermanos"
  three times in a row gave 94.968, 94.958 and 94.974. This run moved two songs,
  "Tres Hermanos" from 94.9659 to 94.9674 and "Morenita" from 123.9916 to
  123.9993, and made their pads and loops 1 to 2 ms shorter (positions the same).
  Over a whole song that is 3 ms and 12 ms. The rehearsal gave the same two
  values, so a full run repeats; a song analysed alone or in another order may
  not. Where the analyzer keeps something from one song to the next was not found.
- 20 songs are still below 0.5 (the lowest is "when the party's over", at 0.0).
  For those the beats the analyzer finds do not line up on one steady grid well
  enough to back the tempo up. Whether each one's BPM is right was not checked.
- `dance build-graph` and `dance export-als --all`, which the command suggests
  when it ends, were not run. The graph is built from embeddings alone, and those
  did not change; the two Live Sets on this Mac are from May.
- The app was not opened. The recs were compared by calling the recommender on
  the library and on the backup.
- The Mac mini was not touched.
**Next time:** On the Mac mini: `git pull`, then `dance doctor`. If it reports a
pending database change, back up and migrate. Then look at its values:
`sqlite3 ~/.dance/dance.db "select round(avg(bpm_confidence), 2) from audio_analysis where stem_file_id is null"`.
About 0.4 means the old ones: back up, then `dance reprocess --from analyze --all
--skip-embeddings` brings them up to date and makes the pads in the same run.
About 0.8 means they are current, and `dance reprocess --from detect_regions
--all` is enough for the pads. Then `docs/session-1.md`.

### 2026-12-14 — The MacBook's library has its pads; the pipeline no longer dies when two workers open MP3s at once (no DJing, no rig)

**Played:** Nothing. On the MacBook, with no APC40 and no Scarlett. No audio was
played and Live was not used.
**Worked:**
- **The MacBook's library is up to date.** The one pending database change was
  applied, then region detection was run again: 6,975 pads on 280 songs, five per
  column on 277 of them. Beats, sections, cues and loops came out as they were.
  Open in Live no longer skips a column for want of pads. Backups from before each
  step are in `~/.dance/backups/` (`dance.db.pre-alembic-a1c5d9e3f7b2.2026-12-14`,
  `dance.db.pre-reprocess-pads.2026-12-14`).
- **Found on the way: the stock command crashed.** `dance reprocess --from
  detect_regions --all` died after five seconds with a bus error (exit 138). Two
  workers had opened MP3s at the same moment, and the library that reads audio
  files is not safe for that. It was not Demucs and not MPS. The pads run above was
  done with one worker.
- **Fixed.** Every audio file is now read through one function that lets one thread
  read at a time (`dance.audio.loading.load_audio`). The samples it returns are the
  same as before, bit for bit. A test fails if any code reads audio another way.
- Checked on real songs, on scratch copies of the library only:
  - With a test that makes two MP3 opens land at the same instant, the old code
    died in 10 of 100 two-thread trials and 2 of 10 pipeline runs. The fixed code
    died in none, and the test could never get two opens to meet.
  - Nothing else changed. Old code and fixed code each ran the same 20 songs
    through all five stages: the two results are identical row for row, the 99
    embeddings bit for bit. With Demucs' random shifts off, the stems of two songs
    came out byte for byte the same. The lock costs about 1% on a real stage
    (864 ms per song before, 874 ms after, inside the noise).
  - Two songs went through all five stages from nothing (Demucs and CLAP for
    real, stems written to a scratch folder).
  - The stock command on all 280 songs, two workers, the run that had crashed:
    finished in 150 s with no errors (one worker took about 235 s) and left
    every table identical to the library's.
- The numbers and the crash's signature are in `docs/troubleshooting.md`, "Bus
  error when two workers open MP3s at once".
- Seen on the way: this library's BPM confidence values came from the analysis run
  of 2026-10-13, which started before the change that raises them was committed
  that day. Re-analysing 20 songs on a scratch copy raised all 20, from 0.40 to
  0.83 on average; the BPMs themselves did not move. The whole library was
  re-analysed later the same day: see the entry above.
**Broke / not known yet:**
- The deep tagger (`dance tag --deep`) was not run: its model is not on the
  MacBook. What it loads was checked sample for sample.
- The Mac mini was not touched. It still has the crash until it pulls this change.
- Songs 131 and 222 ("Open Doors") are still in `error` from stem separation (MPS
  out of memory). Not looked at.
**Next time:** On the Mac mini: `git pull`, then `dance doctor`. If it reports a
pending database change, back up and migrate, then `dance reprocess --from
detect_regions --all` (safe with two workers now). Then `docs/session-1.md`.

### 2026-12-14 — The app follows faders and Track Activators; the effect buttons are gone (no DJing, no rig)

**Played:** Nothing. On the MacBook again, with no APC40 and no Scarlett. Live was
opened once with its audio off, to read faders and Track Activators back. Nothing
was loaded, played or saved.
**Worked:**
- **The Booth leaves out what you cannot hear.** A column whose fader is at the
  bottom, whose track is switched off (its numbered Track Activator) or whose deck
  is fully behind the crossfader no longer counts in the stems the recs are scored
  against, in the key, or in the play log. Its chip above the pads says `down`,
  `off` or `behind` in place of its name. So a bass swap done on the faders alone
  now shows up.
- Found on the way: the recs counted every stem in a row as playing when any pad in
  that row played. A stem now counts only when its own pad is the one playing.
- The HPF / REV / DLY / Riser buttons and their routes are removed. Reverb and delay
  are where they always were, on the APC40's Sends knobs.
- Checked against Live 12.4.1 on the MacBook, with nobody at the rig: Live reported
  every deck fader and both switched-off Mix tracks as soon as the app connected,
  and each fader, Track Activator and crossfader move reached the chips.
**Broke / not known yet:**
- Not watched with a song playing. The chips were checked against Live; the recs,
  the key and the play log only in the app's tests.
- A Solo that silences the other columns (the switch on Solo, not on Cue) is
  invisible to the app: Live does not report that switch.
- A fader anywhere above the bottom twentieth of its travel counts as fully up.
**Next time:** `docs/session-1.md`, on the rig. Part 2 has a new item for this:
fader 2 to the bottom, the Track Activator of column 3, the crossfader to A. Then
the three decisions that are left.

### 2026-12-14 — A practice ladder, and what the rig is missing (no DJing, no rig)

**Played:** Nothing. Worked on the MacBook with no APC40 and no Scarlett attached,
and Live was not opened. Everything below comes from the code, the `.als` template,
Akai's documents and Live's own APC40 script.
**Worked:**
- A practice page, `/course/practice.html`: twelve lessons on a pretend rig, each
  one watched, then done with a phrase clock and hints, then without, then on the
  APC40. It grades each take (changes on the one, one bassline, no hole, nothing in
  the speakers before the headphones). Also a control map of the APC40.
- The course and `docs/session-1.md` now describe the rig as it is: a prepared Set
  from **Open in Live**, rows that are sections, pads that restart and do not stop.
**Broke (found by reading, not by playing):**
- **Every Set the app writes comes up with Cue Out on 1/2 and solo-in-place.**
  Until both are changed by hand, Solo on the APC40 mutes the room or cues into
  the speakers. After every Open in Live.
- **There is no filter on the rig**, and the Booth's HPF / REV / DLY buttons can
  never enable: they look for tracks the Set does not have. The filter-on-a-send
  setup the course used to teach cannot cut lows at all. (The buttons were removed
  the same day, see the entry above. The filter is still missing.)
- Reverb and delay were there all along: Live's stock returns are in every Set,
  on the APC40's Sends knobs. (Claude had said the returns looked empty. Wrong.)
- The app never hears a fader, so a stem with its fader at zero still counts as
  playing. (Fixed the same day, see the entry above.)
- The pad colours, the page turn with Bank, and the record button have never been
  looked at or listened to on the rig. Neither has Phase 0.
**Next time:** `docs/session-1.md`, on the rig. Then answer the five decisions in
`docs/proposals/apc40-practice-and-rig-gaps.md` (two were answered the same day;
three are left).

### 2026-08-01 — Live's auto-warp is wrong on stems (measured, not guessed)

**Played:** No DJing — but for the first time the rig was measured *while running*,
against real Live with real stems, instead of against fixtures.
**Worked:**
- **Found the thing that would have ruined session 1.** The OSC load path never
  set warp — `create_audio_clip` then `set_clip_name`, nothing else — so every
  stem inherited Live's own auto-warp guess. Read each clip's warped beat-length
  back over OSC and divided by source duration to recover the tempo Live picked:

  | track | ours | drums | bass | vocals | other |
  |---|---|---|---|---|---|
  | 1 | 126.05 | 124.98 | **113.71** | 124.28 | 123.57 |
  | 2 | 123.05 | 123.98 | **112.85** | 122.68 | 123.40 |
  | 3 | 126.05 | 122.44 | **73.16** | 123.91 | **147.73** |
  | 4 | 129.20 | 127.97 | 126.90 | **62.99** | **63.86** |
  | 5 | 129.20 | 129.22 | 127.53 | 129.53 | 130.44 |

  4 of the first 4 tracks had at least one badly mis-warped stem; bass wrong on
  3 of 5. Nothing errors — the stem just drifts, which feels exactly like *you*
  fired the wrong thing. Track 5 was clean, so it's not universal.
- Shipped: warp pinned to Beats on every load (matches the `.als` writer, which
  always did this — the two paths had silently diverged); `check_warp_at` +
  `POST /ableton/warp-check/{scene}`; an 18 s-delayed audit from the companion
  into a sticky amber banner naming the cell and the fix (`*2` / `:2`).
- 2026-11-24, step 4 of `docs/proposals/cue-pads-prepared-set.md` (checked against
  Live 12.4.5 over OSC, not listened to): a load sends each stem's own warp mode
  and writes the song's tempo grid onto its clips, and the audit checks that grid
  in place of the length comparison.
- Two timing facts that shaped the design, both measured: a fresh clip reports a
  **placeholder** length (= project tempo) for ~13–15 s, so an inline check reads
  it and always says all-clear; and **stamping the project tempo before loading
  does not stick** — Live's auto-warp overwrites it. See
  [`docs/proposals/warp-guard.md`](docs/proposals/warp-guard.md).
- Wrote [`docs/session-1.md`](docs/session-1.md) — a 45-minute script that starts
  on the **mix cells** (Live warps full mixes reliably) and only brings stems in
  at Part 4, with the audit on.

**Broke:** Nothing regressed — 453 tests green, no new ruff/mypy findings. But
the honest read is that the app has never once been played, and the reason it
felt unplayable was real, not nerves.
**Next time:** Run `docs/session-1.md` end to end. Then the 5-minute test in
`warp-guard.md` (Auto-Warp Long Samples OFF → stamp tempo → load → read back) —
if the stamp survives, that's the real fix and stems become trustworthy.

### 2026-06-14 — Plan-grid port: a Set IS its plan (no DJing)

**Played:** No DJing — the recommender "brain" landed on this branch and the whole set surface was rebuilt around it.
**Worked:**
- Collapsed everything onto **one surface**: the plan grid (`RoleColumnsGrid`). Five role columns — Drums · Bass · Vocals · Other · Song — each stacking my queued picks on top and recs below. The *same* grid renders in two modes: Booth (`mode="live"`, recs tail what's playing in Ableton, ⤒A/⤒B to load a pick onto a deck) and Set view (`mode="plan"`, recs scored against the rest of the plan, no deck-load). Shared ▶ preview + ScoreBreakdown row.
- A **Set is now its plan**: a JSON `plan` column on `sets` (`{role: [track_id,...]}`, roles = drums/bass/vocals/other/song; "song" == the recommender's "mix"). Built by queuing from per-role recs (＋) or ⌘K (appends to the Song column, server-side merge). Migration `b7d4e2f1a9c3` — additive, no other schema change.
- New backend on the sets router: `GET/PUT /sets/{id}/plan`, `POST /sets/{id}/plan/append`, `GET /sets/{id}/plan-recs?role=`. `/recommend/by-column` now also takes `trailing_track_ids` for journey context. Plan-queue helpers in `src/dance/core/set_queues.py`; the unified brain in `recommender/scoring.py` + `journey.py` + `structure.py` (trend-aware vibe, halftime-aware BPM ±8, kick_density/presence/timbre, transition_fit). See [`docs/proposals/rec-brain-port.md`](docs/proposals/rec-brain-port.md).
- **Retired:** the SetRail slide-out (⌘\\) + tail-recs, the ColumnRecBanner per-column banners, the dnd-kit per-track SetTrack editor, and the scenes/storyboard set models. `set_tracks` + `/sets/{id}/tail-recs` still exist in the backend but are legacy (UI doesn't touch them). Marked the three Set-Rail proposals SUPERSEDED and updated the Sets section of `docs/api.md`.
**Broke:** Nothing live — backend + UI rewire, no real set yet. Per workflow rule 2, the brain was verified on the real 353-track library (not just synthetic fixtures), but the *flow* of building a plan in the grid and firing it at the gear hasn't been touched in anger.
**Next time:** Same as yesterday — stop editing and DJ. Build one real plan in the grid, load it into Live, and confirm ⤒A/⤒B + per-role recs feel right mid-mix.

### 2026-06-13 — Docs/course fix pass (drift cleanup, no DJing)

**Played:** No DJing — documentation + course correction pass while a real pipeline run was in flight elsewhere.
**Worked:**
- Course (`docs/course/index.html` + the companion-app mirror, kept byte-identical): fixed the library path (`~/Music/Dance/library` → `~/Music/DJ/library`); rewrote Move 1 (The Fade) to the 2-deck fader map (1–4 = Deck A, 5–8 = Deck B, Mix off-fader) and the hardware A/B crossfader; corrected the 4th rec signal (Energy match → Tag overlap) and added that live banners re-score on the active stem combo (embedding + key + BPM); added a Cue-is-additive heads-up; added the one-lead-vocal rule and an "anchor is home" strategy framing; promoted record-and-listen-back into a per-session habit from Lesson 1.1; added a weekly "recs-off rep" exercise; added an "ingest stalls" note (ffmpeg, ~580 MB first-run weights, SIGBUS on Py3.14).
- Repo docs: updated `dj_ux_flow.md` + `vision.md` to the 8-column 2-deck grid (Mix moved to per-deck header chips; crossfader now used) and the actual rendered Booth surfaces (TwoDeckStrip/Crossfader/BoothColumnHeaders, no ComboStrip/MasterVisualizer/PlayedStrip); rewrote `als-export.md` to the 10-track 2-deck shape with the "clips are scaffold decoys, live-load through the app" framing up front; fixed `troubleshooting.md` (real CSV path `scripts/yt_dlp_csv_import.py` + new `dance ingest` wrapper; added a Demucs SIGBUS/exit-138 entry); flagged `proposals/hardware-fx-runbook.md` SUPERSEDED (wrong FX return-track names); updated `CLAUDE.md` Booth surfaces.
**Broke:** Nothing run live — docs only. The course had drifted badly from the shipped 2-deck layout; the single-deck "5 columns on faders 1–5" map was the most misleading bit.
**Next time:** Stop editing docs and DJ. Pick the gig date (see "How to actually get there"), check Phase 0 off, record the session.

### 2026-05-22 — Booth UX hardening + visualizers + deck-state persistence

**Played:** No DJing yet — UX iteration pass.
**Worked:**
- SceneGrid at top of Booth (was buried below banners), tap-to-stop on cells + row labels (was fire-only), bigger emerald playing-state visual + 🔁 loop badge.
- VU meter in MasterStrip (sum of deck-column meters via AbletonOSC subscription — a separate output_meter_level per deck column).
- Master Stacked Stems visualizer below the grid: one row per stem role (drums/bass/vocals/melody), each rendering the *actual stem audio* waveform with a wrapping playhead derived from Live's master beat clock.
- CueStrip surfaces what's auditioning in headphones (parallel to ComboStrip's master surface), with `→ Load … to master` one-click commit.
- BPM editor became a slider popover with genre-anchored ticks (chill / hip-hop / house / techno / trance / d&b), explicit Apply button so glancing drags can't change tempo mid-set.
- Cell-level loads: rec card buttons are now column-specific (`Load drums` / `Load bass` / etc.) and only load that stem; a separate `Load song` button on stem cards loads all 4 stems anchor-style.
- "OSC" → "Live" relabel + heartbeat green-dot tooltip; dropped the confusing "X decks loaded · out-of-sync" chip.
**Broke:**
- Bridge restart was wiping `_deck_cells` even though Live still had the clips loaded → SceneGrid showed empty. Fixed two ways: (a) bridge persists state to `{settings.data_dir}/deck_state.json` atomically on every mutation + restores on `start()`, and (b) new `POST /api/v1/ableton/decks/resync` scans Live's deck-column clip slots, parses clip names back to `Track` ids via DB lookup, and adopts them into bridge state. A small `↻ resync` button in MasterStrip triggers the latter.
- `playing_slot_index` wasn't subscribed per-deck-column → `AbletonState.playing_clips` stayed empty so the FE never saw firing cells (VU meter worked but visuals showed "silent"). Fixed by subscribing in `_subscribe_deck_columns` alongside the meter subscription.
**Next time:**
1. Wire up the Scarlett 4i4 physically when it arrives (outs 1/2 master, 3/4 cue) and confirm preview audio leaves on 3/4 only.
2. Try a 30-min real set — see what breaks and what needs rethinking.
3. Set/crate refactor — ✅ shipped 2026-05-23 as the Set Rail consolidation. Sets are DB-persisted and named, the Crate view is retired (Pipeline is the inventory surface, Cmd-K is the search), and the active set drives tail-rec scoring against its trailing arc. See [`docs/proposals/set-rail-and-search-consolidation.md`](docs/proposals/set-rail-and-search-consolidation.md).

### 2026-05-18 — Scarlett 2i2 → 4i4 swap (cue routing unlocked)

**Played:** No DJing yet — hardware change session.
**Worked:** Pulled the Scarlett 4i4 upgrade forward from "9-12 months out" because the cue/preview workflow in the companion app makes no sense without an independent stereo cue out. Sweetwater 45-day window made it cheap to swap inside the original buy.
**Why now:** The proposed "preview before committing" UI (small ▶ on every rec / anchor card) requires the candidate to be auditioned in headphones without leaking to the master. A 2-output interface physically can't do that.
**Broke:** Nothing yet — Kyle's RMA paperwork is the next dependency.
**Next time:**
1. Wire 4i4 per the updated runbook: outs 1/2 → Edifier, outs 3/4 → Bose via GPM-103.
2. In Ableton Preferences → Audio → Output Config, enable both pairs; set Master → 1/2, Cue Out → 3/4. Toggle the mixer's solo button into Cue (PFL) mode.
3. Solo a clip → confirm it plays in headphones only.
4. Then green-light the FE cue/preview build (decoupled from this hardware day; lands as its own PR).

### 2026-05-16 — Bootstrap day (audio source meltdown + recovery)

**Played:** Library bootstrap, no DJing yet.
**Worked:**
- All hardware docs + project docs in place (HARDWARE / ORDER / CLAUDE / LEARNING).
- 66 of your own tracks symlinked into `~/Music/DJ/library/` (from `~/Music/Music/My Music/` + Beatport purchases). Pipeline ingests these natively.
- Pipeline analyze stage running ~5 s/track on M2 Pro — projecting ~6 min for analyze, ~30 min for Demucs separation, total ~45 min to a fully-loaded library.
- Hardware swap: messaged Kyle to upgrade Scarlett 2i2 → 4i4 (for independent cue).

**Broke:** Spotify ingest. The path was supposed to be simple — `dance config --spotify-playlist <url>` then `dance sync`. It is not simple anymore.

Three escalating blocks, **3 hours of fighting**:

1. **spotDL default token hang.** The shared `client_id=5f573c9620494bae87890c0f08a60293` is rate-limited to oblivion. Created our own Spotify dev app on the dashboard → fixed.
2. **Spotify Web API endpoint deprecation (2024-11-27).** New apps cannot access `/v1/playlists/{id}/tracks` regardless of auth (client-credentials OR user-auth with `playlist-read-private` scope). Returns HTTP 403, no workaround within spotDL. Pivoted to **Exportify** (https://exportify.net) for CSV export — works because Exportify's old dev app is grandfathered.
3. **YouTube anti-bot wall.** With the CSV in hand, `yt-dlp` was supposed to fetch each track from YouTube Music. YouTube's 2025-2026 escalation now requires: latest yt-dlp + Node.js + `yt-dlp-ejs` + `bgutil-ytdlp-pot-provider` (Docker server on :4416) + browser cookies. Even with **all of that**, we got "Only storyboard images available" — the n-challenge signature solver is intermittently broken.

**Pivot that actually worked:** Symlinked your existing 66 tracks. You already owned what you needed. (Lesson: check what you have *before* fighting third-party APIs for 3 hours.)

**Permanent docs added to repo:**
- [`docs/troubleshooting.md`](docs/troubleshooting.md) "spotdl rate limiting / Spotify Web API restrictions (Nov 2024+)" + "Loading audio from a local folder (no Spotify needed)"
- bgutil + EJS plugins kept installed for any future yt-dlp retry — Docker container `bgutil-provider` runs on `localhost:4416`. Restart with `docker start bgutil-provider`.

**Next time (in order):**
1. Open one of the exported `.als` files in Live, hit play, confirm sound out of Bose headphones.
2. Set up APC40 → Session View mapping (Live's APC40 mkII Reference PDF, built into Live's help menu).
3. Stem-mix a single track — fade vocals in/out, EQ-sweep the bass, listen.
4. **Don't open YouTube/Spotify fight again.** When you want more tracks: buy 5-10 you actually intend to mix on **Beatport** (320 kbps MP3 or AIFF, ~$2-3/track, instant). Drop in `~/Music/DJ/library/`, run `dance process`. Done.

---

## Reference (don't rewrite, just link)

| Thing | Where |
|---|---|
| The practice page (12 lessons, APC40 control map) | `http://localhost:5173/course/practice.html`, source in [`docs/course/`](docs/course/) |
| The plan for the rig's gaps | [`docs/proposals/apc40-practice-and-rig-gaps.md`](docs/proposals/apc40-practice-and-rig-gaps.md) |
| Why this hardware | [`HARDWARE.md`](HARDWARE.md) |
| Receipt / warranty windows | [`ORDER.md`](ORDER.md) |
| What a generated `.als` contains | [`docs/als-export.md`](docs/als-export.md) |
| Every `dance` CLI command | [`docs/cli.md`](docs/cli.md) |
| API + WebSocket reference | [`docs/api.md`](docs/api.md) |
| AbletonOSC install | [`docs/abletonosc_setup.md`](docs/abletonosc_setup.md) |
| When things break | [`docs/troubleshooting.md`](docs/troubleshooting.md) |
