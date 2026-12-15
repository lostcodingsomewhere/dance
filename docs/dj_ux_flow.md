# DJ UX flow

What the user does during a set and what information they need at each moment. Reference doc for UX decisions.

**Read [`vision.md`](vision.md) first.** This doc assumes the live-remixing style declared there. Scope: solo, APC40 mk2 + Ableton Live 12.4, 30–90 min living-room sets.

## The loop, in stem terms

Performance is a continuous loop with three nested clocks. Same shape as any DJ flow, but **the unit at each clock is a stem, not a song.**

```
                  ┌─────────────────────────────────────────┐
                  │       SET ARC  (10–60 min horizon)      │
                  │   energy curve, vibe drift, fatigue     │
                  │                                         │
                  │   ┌─────────────────────────────────┐   │
                  │   │   NEXT SWAP  (5–60 s)           │   │
                  │   │   pick column, pick cell, fire  │   │
                  │   │                                 │   │
                  │   │   ┌─────────────────────────┐   │   │
                  │   │   │  NOW  (0–8 bars)        │   │   │
                  │   │   │  the current combo,     │   │   │
                  │   │   │  ride the groove        │   │   │
                  │   │   └─────────────────────────┘   │   │
                  │   └─────────────────────────────────┘   │
                  └─────────────────────────────────────────┘
```

Each clock has different attentional demands and different "what do I need to see right now" answers.

### NOW — 0–8 bars

What's happening: a combination of stems is playing (anywhere from 1 stem to all 5). The user is **listening** and reacting — riding stem faders on the APC40, pushing the kick, pulling vocals out for a breakdown, sweeping a filter. They are not reading.

| Need | Source |
|---|---|
| What stems are currently active? | Scene grid: which cells are lit |
| Where am I in the loop? | A pulse on every beat on the playing cells. There is no bar or phrase counter yet (`proposals/apc40-practice-and-rig-gaps.md`, track D) |
| Will anything end soon? | "Loop ends in N bars" callout on non-looped clips |
| What's the master BPM / key of the combo? | Master strip |

**Eyes-on demand: low.** Ambient, peripheral-vision glanceable. Hands on faders, ears on speakers.

### NEXT SWAP — 5–60 s

What's happening: the user decides to swap one stem (or layer in a new one). They're **shopping a single column.**

Decision: "I want different/new [drums | bass | vocals | other | a full anchor song]." Then: scan that role column's recs in the plan grid, pick a candidate, load it onto a deck (⤒A / ⤒B), fire it. Live's clip-launch quantize handles the timing — the swap happens on the next phrase boundary (typically bar or beat-quantized).

This is the highest-frequency decision in the loop. In song-mode DJing the picker fires every 3–5 minutes; here, **swaps fire every 30–90 seconds**. Cognitive load per decision is lower (one stem, not a whole song) but the cadence is higher.

| Need | Source |
|---|---|
| Per-role rec stream | The role column in the plan grid (RoleColumnsGrid, `mode="live"`): recs hang below your queued plan picks, live-rescored against the playing combo + trailing-journey trend |
| Your planned next pick for the role | The plan zone on top of the same column — queued picks (emerald edge), if a set is active |
| Compat with current combo | Per-card ScoreBreakdown chip row: embedding / key / BPM / energy / timbre / transition-fit |
| Search escape hatch | ⌘K hybrid search (fuzzy + CLAP vibe); a chosen result appends to the Song column's plan queue. Versions of one song sit together, the first with an "N versions" chip ↓ and ↑ highlight a row; Enter loads it in the Booth and adds it to the plan in every other view; ⌘Enter always adds to the plan. With no active set, the row says so. A song loaded from the palette gets the same warp check 18 seconds later as one loaded from a rec card. A Spotify result the library already holds is marked "in your library" and planning it adds the library's track without a download. |
| Versions the library does not have yet | Set view only: **Versions** on a queued song in the Song column lists that song's other versions on Spotify, each with what it is and how long ("Layton Giordani Remix · 3:35"), and says which ones the library already has. **Get** downloads one and queues it right after the song; it can be played once *Process now* has run in the Pipeline view. A download that failed shows **Try again** |
| An original's remix (or the other way round) | Versions of the songs in the plan (Set view) or on the decks (Booth) lead the Song column with a **version** chip saying what it is and how long ("Club Mix of Shallow Water · 3:10"). In the Set view ＋ queues it right after its original; in the Booth the ⤒ for the deck beside the original is ringed |
| Cue before firing | Per-card ▶ preview button → cue bus (Scarlett 4i4 outs 3/4 → headphones, master unaffected) |
| Load it onto a deck | ⤒A / ⤒B on the card picks the deck at load time. The pick lands as five cue pads per column on the page in front of you, or on the next page where that deck is free, and the Booth follows it there. Nothing already in Live is replaced |
| Fire it | Tap cell in SceneGrid OR launch from APC40 |

**Eyes-on demand: medium-high.** Scanning a role column's recs, reading ScoreBreakdown chips. Faster cycle than song-mode picking.

### SET ARC — 10–60 min

What's happening: the user is shaping the trajectory across many swaps. Decisions here are at the level of "the past 5 minutes have been heavy, time to pull back".

| Need | Source |
|---|---|
| Energy curve over time | Compact sparkline inline in MasterStrip (always visible) |
| Recent stem swaps | Recent-plays history in the MasterStrip's session chip |
| What did I plan to bring in next? | The plan zone (queued picks) on top of each role column — the set's plan, mirrored live |
| Have I leaned hard on one source? | "Used N× already" badge on tracks heavily mined (v2+) |
| Set shape vs intent | Optional set-arc template overlay (v2+) |

**Eyes-on demand: occasional.** Glanced at every 5–10 minutes during lulls — but because both signals live in the MasterStrip at the top, no surface switch is needed.

## Surfaces in the live-remixing Booth

Top-to-bottom layout (current; mirrors what's in `views/Booth.tsx`):

| Surface | Where | What it answers |
|---|---|---|
| MasterStrip | Top bar (rendered by the app shell, above the Booth view) | BPM (click → genre-anchored slider with explicit Apply) · KEY · combo VU meter · energy arc · a health light that reads **Live**, **Live not answering**, **Server down** or **Restart server** (it asks `GET /ableton/health`; a banner under the strip says when the server is down; **Restart server** means the server answered 404 because it was started before that route existed) · resync · vibe search · the four view tabs, always visible · the Setup light (yt-dlp, ffmpeg, cookies, Spotify keys, yt-dlp more than 90 days old, downloads that failed) · session chip (play count + end-set) The tempo chip reads "A 120 · B 127" for the songs playing on each deck, or else the songs on the page in front. It is left out when a playing song has no tempo. A record stop that does not reach Live leaves the record timer running. A session whose last play was over four hours ago is ended when the Booth opens or the next clip fires, and that clip starts a new one. ÷2 and ×2 are disabled when the result would leave 40 to 240 BPM. A command that fails says so in the banner under the strip ("Couldn't load Half Light onto Deck A: …"). |
| TwoDeckStrip | Just below MasterStrip — "what's playing right now?" | Two panels, one per deck (A / B). Each panel stacks its four playing stem waveforms (drums / bass / vocals / other) for that deck, with live playhead from Live's per-clip `playing_position`, faint colored section bands behind the peaks, unicode section icons (▲ buildup, ▼ drop, ◌ breakdown, ◇ bridge, ▷ intro, ◁ outro, ● verse, ★ chorus) at section starts with hover-tooltips, and click-to-scrub. The per-deck Mix/anchor reference shows as a header chip on its panel. When the deck's song has cue pads, a row of up to five cue buttons (`1 intro`, `3 drop`, …, coloured by section) sits above the waveform; one click starts every loaded stem of that song from that cue, and the button of the cue that is playing is ringed. With nothing playing on a deck, its panel shows the song on the page the SceneGrid is on. (Replaced the earlier single-deck ComboStrip / MasterVisualizer surfaces.) The header has play, stop and PFL and no effect buttons: the HPF, REV, DLY and Riser buttons were removed on 2026-12-14 because they could never enable, and reverb and delay are on the APC40's Sends knobs (`proposals/apc40-practice-and-rig-gaps.md`, track C). |
| Crossfader | Between the two deck panels and the grid | Mirrors the APC40 hardware A/B crossfader; drag on-screen to set. A on the left, B on the right — blends Deck A's stems against Deck B's. |
| BoothColumnHeaders | Above the SceneGrid | 8 fader-order chips (DRUMS A · BASS A · VOCALS A · OTHER A · DRUMS B · … · OTHER B), one per APC40 strip, A/B sharing a role hue. Per-chip Solo "S" button cues that deck through Live's Solo/PFL bus → headphones. A chip also says in one word when its column is not being heard: `off` (its track is switched off with the Track Activator), `down` (its fader is at the bottom) or `behind` (its deck is fully behind the crossfader). The word takes the role name's place, because a chip has room for one of the two; the fader number, the role icon and the colour still say which column it is, and the tooltip gives the name and the reason. A column in that state is left out of the stems the recs are scored against, the key in the MasterStrip and the play log, even while its clip plays (`lib/heard.ts`). Mix/anchor is not a column here — it's a per-deck chip in the TwoDeckStrip header. |
| SceneGrid (8 cols × 5 rows, one page at a time) | The centerpiece | Canonical APC40 mirror in **fader order**, grouped by deck: drums_a, bass_a, vocals_a, other_a, drums_b, bass_b, vocals_b, other_b. It shows one **page** of five scene rows, which is what the APC40's pads show at once. A page strip above the rows (`PAGE 1 2 3`) switches page; a green dot marks every page with something playing, and a button's tooltip names the songs on that page. A pad that Live starts at one of the song's five cues carries a chip with the cue number and section (`3 drop`), coloured by section and dimmed where that stem is silent at the cue. Tap a cell to fire one stem; tap a row label to fire/stop the whole scene (anchor mode). Tap a playing cell or row to stop it. Hover any loaded cell → a small × in the top-right; the first click arms it ("remove?"), a second click removes that one stem from the grid. Each pad is one line: the cue, then the song's title, shown once per run of the same song in a column. BPM, key, energy and length are on the title's tooltip. |
| CueStrip | Conditional, appears when previewing | The parallel-to-master cue surface. Shows what's auditioning in headphones (Scarlett 4i4 outs 3/4), with the source track's full waveform (same section bands + cue icons as TwoDeckStrip), ⏹ stop, and a "→ Load … to master" one-click commit. |
| RoleColumnsGrid — **the plan grid** (5 role columns) | The spine, below the cue strip | The one surface the app is built around. Five role columns — DRUMS · BASS · VOCALS · OTHER · SONG — each stacks your **queued plan picks on top** (the plan zone, emerald-edged, with × to remove) and **recommendations below**. In the Booth it renders `mode="live"`: recs tail what's playing (combo embedding + trailing-journey trend) and each card carries ⤒A / ⤒B to load that pick onto a deck. Every card has a ▶ cue preview and a ScoreBreakdown chip row. ＋ on a rec queues it into the plan; with no active set the plan zone is hidden and it's just the live recs. In the Booth the plan is a box three rows tall that scrolls inside itself (one line per pick: title, ▶, ⤒A, ⤒B), the pick count sits in the column header, and each rec is a fixed-height card, so four recs per column stay on screen at 1920×1080 whatever the plan's length (measured 2026-11-24 with a 20-song Song column; three where two version cards lead, and three at 1512×982). With nothing playing and picks in the plan, recs are scored against the plan and labelled "from your plan". A pick that is still downloading or failed says so and cannot be previewed or loaded. |

The plan grid is a flat 5-column CSS grid (`grid-cols-5`) — one column per role, in the order drums · bass · vocals · other · song. It does **not** line up with the 8-column SceneGrid above it (that mirrors the APC40's 4 roles × 2 decks); the plan grid is role-keyed, deck-agnostic, and the deck is chosen per-load via ⤒A / ⤒B.

There are no sidebars. Glanceable signals (energy arc, session/play count) live in the MasterStrip so the SceneGrid + plan grid own the center. The SceneGrid always shows five rows. The Booth follows Live during a set played from the APC40: when pads start, the grid turns to their page, and a page you turned to yourself stays until the next pad starts. A load that lands on another page also switches the grid to it. A deck's ▶ fires the row that last started on that deck, or the row last loaded onto it; a row armed in a set Live no longer has is forgotten. A deck with the crossfader fully on the other side (within 5% of the end) is not heard: a song cued there is not logged as a play, does not set KEY and is not scored against by the recs until the crossfader lets it through. The same goes, column by column, for a fader at the bottom (the lowest 5% of its travel) and a track switched off with its Track Activator, so a song started with its faders down is not logged until one comes up, and a bass swap made on the faders alone changes what the recs are scored against. The recs also count only the stems whose own pad is playing; until 2026-12-14 a pad playing in a row counted every stem in that row, including the other deck's. When Live opens a Set, the Booth reads it by itself: no `↻ resync` press is needed after **Open in Live**. (There is no PlayedStrip footer; play count + end-set moved into the MasterStrip's session chip.)

## The audition loop (keyboard)

Planning is one repeated motion: **look → hear → decide → next**. Driven by
mouse, each pass costs two trips to 28px buttons (▶ then ＋), so triaging a
single screenful — 5 roles × ~4 recs — is around 40 precise mouse moves. That
is what makes building a set feel like data entry instead of listening.

The plan grid is keyboard-driven, in **both** modes:

| Key | Set (`mode="plan"`) | Booth (`mode="live"`) |
|---|---|---|
| `↑ ↓` | move within a column — plan picks and recs read as **one** list, so ↓ crosses the seam | same |
| `← →` | move between role columns, staying in the same zone; empty columns are skipped | same |
| `space` | audition the focused card in headphones (toggles) | same |
| `enter` | **add to plan** | **load Deck A** |
| `shift+enter` | — | **load Deck B** |
| `esc` | stop the audition; a second press releases the cursor | same |

The motions are identical on purpose and only the commit verb changes. That is
what makes planning double as *rehearsal*: the hands learn one vocabulary and
it transfers to the booth, instead of the two surfaces teaching conflicting
habits. The bindings are printed under the grid — a shortcut nobody knows about
is a shortcut nobody uses.

Two deliberate choices worth keeping:

- **Moving does not audition.** Auto-preview on move is tempting, but every
  preview creates and fires a real clip in Live, so arrowing through twenty
  candidates would machine-gun the Cue track. `space` is one keystroke.
- **Committing holds the cursor's slot**, so the next candidate slides under it
  and triage continues without an arrow key between picks. Getting this right
  required distinguishing a list that is *empty* from one that is merely
  *in flight* — see `lib/gridShape.ts`.

Clicking a card also moves the cursor there, so mouse and keyboard compose
rather than competing for "the current card".

## What information must be co-located

Some things must be visible in one glance, no tab-switching:

- **Per-role rec stream + that role's plan queue, in one column.** Each role column stacks your queued plan picks over its live recs, so picking a vocal means seeing both your planned move and fresh candidates in the same place.
- **Current playing combo + all rec streams.** Recs are scored against the combo, so the combo has to be readable while shopping.
- **Master BPM/key + per-card ScoreBreakdown chips.** Compatibility is a relationship; both sides visible.

Things that can be separated by a tab/keystroke:

- Pre-set planning — the **Set** view renders the *same* plan grid (`mode="plan"`): same five role columns, but recs are scored against the rest of the plan + the plan's journey, and there's no deck-load (you're queuing, not firing). Library browse is folded into the ⌘K palette.
- Pipeline / Ops / Settings (administrative). Pipeline doubles as the library inventory surface.
- Session history beyond the current set.

## Attention pattern

| Phase | Primary | Secondary | Background |
|---|---|---|---|
| NOW (combo grooving) | Ears + APC40 hands | Glance at SceneGrid for playing cells | — |
| SHOPPING (deciding swap) | The focused role column in the plan grid (recs + your queued picks) | Current combo summary | Set arc / energy sparkline |
| SWAP MOMENT (loading + firing) | ⤒A/⤒B on the rec card, then SceneGrid tap or APC40 | Beat indicator | — |
| LULL (combo locked in) | Set arc / the plan zone (queued picks per role) | Library / vibe search via ⌘K for next-but-one | — |

A well-tuned single-surface UI should support this pattern without forcing the user to remember where to look.

## Hardware constraints

Non-negotiable for this user (see [`../HARDWARE.md`](../HARDWARE.md)):

- **APC40 mk2 — 8×5 clip grid.** Hardware-fixed. Each row = scene; the 8 columns are stem-role × deck tracks (drums/bass/vocals/other × A/B, in fader order). The companion app's grid mirrors this orientation, and the 8 channel faders map 1:1 in that same order, grouped by deck, so **Deck A is faders 1 to 4 and Deck B is faders 5 to 8** (drums, bass, vocals, other on each deck). The hardware A/B crossfader blends Deck A against Deck B.
- **Ableton Live Standard 12.4.** Audio engine, mixer, clock, clip-launch quantize, master out. Not negotiable.
- **Mac mini M4 (24 GB), since 2026-05-30.** Runs Live, the backend and the companion app. The MacBook Pro M2 Pro before it is no longer the DJ machine.
- **No Bluetooth audio path.** Wired-only.

## Glossary

- **Combo** — the current set of playing stem cells. The thing the listener hears.
- **Swap** — firing a new cell in a column where one cell is already playing, replacing it.
- **Layer** — firing a cell in a column that's currently silent.
- **Anchor** — firing a whole row to play the original song combo. Recovery / fallback move.
- **Stem role** — drums / bass / vocals / other (+ **song**, the full-track anchor; the recommender calls it `mix`). These five roles are the columns of the **plan grid**. In the 8-column SceneGrid each of the 4 stem roles also occupies two columns — one per deck (A / B) — with mix/anchor as a per-deck header chip.
- **Cell** — the intersection of a row (track) and column (stem role) in the SceneGrid. One stem of one track.
- **Plan grid** — the RoleColumnsGrid: five role columns, each stacking queued plan picks over recs. Renders `mode="live"` in the Booth (recs tail what's playing, ⤒A/⤒B deck-load) and `mode="plan"` in the Set view (recs scored against the rest of the plan, no deck-load).
- **Open in Live** — the button in the Set view's header. One click writes the plan as a new Live Set file and opens it in Live Standard; click again after changing the plan. See [`als-export.md`](als-export.md).
- **Plan / plan queue** — a Set's intent, stored as per-role queues `{role: [track_id, …]}` on `sets.plan`. The plan zone (top of each role column) shows your queued picks; ＋ on a rec or ⌘K (→ Song column) appends to it. **A set IS its plan.** In the Set view a pick moves up and down with its arrow buttons, and a removed pick can be put back with **Undo** for eight seconds.
- **Rec stream** — the per-role list of candidate stems below the plan zone, scored through the unified brain (combo/journey vibe + halftime BPM + key/timbre/transition-fit) and refreshed on combo change (live) or plan change (plan mode).
- **ScoreBreakdown chip** — at-a-glance per-feature match row on a rec card (embedding / key / BPM / energy / timbre / transition-fit) — relative to the active combo (live) or the rest of the plan (plan mode), not to a single track.
