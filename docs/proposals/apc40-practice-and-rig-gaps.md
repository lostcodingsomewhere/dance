# The APC40 as the instrument: a practice path, and the gaps in the rig

**Status:** PROPOSED 2026-12-14. Tracks A and E are done in the working tree. Track C (option A) and D1 got their go-ahead the same day and are built, also in the working tree. B1 and B2 change the `.als` writer and D2 to D4 are features; they wait for a go-ahead (CLAUDE.md rule 1).

**Read this first:** everything below was worked out on the MacBook, with no APC40 and no Scarlett attached. Live was not opened, except once for the check under Track D1 (audio off, nothing loaded, played or saved). Facts come from the code, the `.als` template, Akai's documents and Live's own APC40 script. Nothing has been tried on the rig. The section "First session on the rig" lists what only the rig can answer.

## What this is for

The aim is to play a set from the APC40, with the screen as something to glance at. Preparation happens on the screen (the Set view); the performance happens on the pads, faders and crossfader.

Three things are in the way:

1. **No practice path.** The course explains the moves. Nothing makes you do one, tells you whether it landed, and then takes the help away.
2. **The rig is missing two things the moves need**, and has controls that cannot work.
3. **The docs teach a rig that no longer exists**: rows that are songs, a pad that stops when pressed twice, a filter built on a send.

## What was checked, and how

| Finding | Where it comes from |
|---|---|
| A new Set comes up with **Cue Out on 1/2**, the same output as the speakers, and its solo flag saved as solo-in-place. | `blank_live12.xml`: the `PreHearTrack` output is `AudioOut/External/S0` ("1/2"); `SoloInPlace Value="true"`. The writer copies the template and changes neither. |
| The Set has **no filter or EQ** on any track. | Template and `writer.py`: no device is added to a deck track. |
| The Set **does** have Live's stock returns: Reverb on return A, Delay on return B, sends at zero. | Template: `A-Reverb` holds a `Reverb`, `B-Delay` holds a `Delay`. (An earlier answer of mine said the returns looked empty. That was wrong.) |
| The Booth's **HPF / REV / DLY / Riser** buttons could never enable. Removed 2026-12-14 (Track C). | `bridge.discover_fx_tracks` matched the names `Filter`, `Reverb`, `Delay`, `Riser` against `/live/song/get/track_names`, which AbletonOSC fills from `song.tracks`: ordinary tracks only, never returns. |
| A high-pass on a send cannot cut a deck's lows. | Signal flow: a send adds the filtered copy to the full signal. `fx-phase-1-runbook.md` is built on this and is now flagged. |
| The app **never heard a fader or a Track Activator**. Fixed 2026-12-14 (Track D1). | The bridge registered a handler for `/live/track/get/volume` and never subscribed to it; nothing read mute. `track_volumes` in `/ableton/state` was always empty. The installed AbletonOSC already had both listeners. |
| A pad waits for the bar; a pad pressed while playing starts again and does not stop. | Template `GlobalQuantisation Value="4"` (1 Bar); clips are written with `LaunchQuantisation=0` (Global) and `LaunchMode=0` (Trigger). |
| What each pad state looks like, the pad note numbers, Bank and Shift, Sends. | Live's `APC40_MkII` script (read from the installed Live, not changed) and Akai's user guide and protocol document. Not seen on the device. |
| The pad colours by section. | `cue_clips.py` and `live-compat.md`: the indices are a guess at Live's palette and have not been looked at on screen or on the pads. |
| Tests. | `pytest`: 1072 passed before this work. After Tracks C and D1: 1077 passed (five new, in `tests/test_osc.py`). The app's numbers are under Track D1. |

## Track A. A practice path (done, uncommitted)

`docs/course/practice.html`, served by the app at `/course/practice.html`. A pretend rig in the browser: the same eight columns, five section rows, Clip Stop row, Scene Launch buttons, faders and crossfader, with four synthesized songs (no audio files) and Live's two timing rules: pads and stops wait for the bar, faders and the crossfader act at once.

Each lesson runs the same way: **Show me** (the page plays it, with captions), **guides on** (a phrase clock and a hint for the next move), **guides off** (no clock, no hints), then **on the rig** (steps and a pass line for the real APC40). The page grades every take against the lesson's rules and says which one broke.

| # | Lesson | What you have to do |
|---|---|---|
| 1 | Make sound | Start and stop pads, move a fader and the crossfader, find out what Play does |
| 2 | Land on the one | Change a pad so the new one starts on bar 1 of a phrase, five times in a row |
| 3 | Your own breakdown | Take the drums and bass out for exactly one phrase and bring them back on the one |
| 4 | Re-edit one song | Play one song's sections in your own order: five changes in a row, each on bar 1 |
| 5 | Add a deck | Deck B's drums and bass replace Deck A's on the one, under A's vocal and melody |
| 6 | Bass swap in a long blend | Layer B's drums under A's for a phrase, swap the bass on the one, take A's drums out |
| 7 | One vocal over the other groove | End with A's vocal alone over B's drums, bass and melody, and hold it for a phrase |
| 8 | Cue first | Hear a song in the headphones, reject it, turn the page, bring the next one in on the one |
| 9 | Hand over in the breakdown | Take A to its breakdown on the one; a phrase later B's drop takes the room |
| 10 | Rescue | Two songs are fighting: make it clean within 8 bars and keep it clean for 8 more |
| 11 | Three songs, one take | Three songs, each alone in the room for a phrase, in order, rules kept |
| 12 | Twenty minutes on the rig | A recorded take from a prepared Set, sent to a friend (a checklist: the page cannot grade it) |

From lesson 5 on, breaking a rule ends the take and the page says which: two basslines together, a bar with no drums or no bass, a swap in the middle of a phrase, a song reaching the speakers before it was checked.

Also on the page: a **control map** of the APC40 (what each group of controls does in Live, what it does on this rig, and what to be careful of), and an **experimental** mode that reads the real APC40 over Web MIDI, with Live closed, so the lessons can be played on the hardware.

What is and is not verified:

- Every lesson's worked take passes and an idle take does not: `companion-app/tests/practiceCourse.test.js`, which also checks the MIDI numbers and keeps `docs/course` and the app's copy identical.
- Lessons 1 and 5 were played by hand in a browser, with the sound off: clicks, drags and the keyboard, a passing take, a failing take, guides off.
- **Not verified:** how it sounds (levels were measured, nobody listened), the Web MIDI mode (no device), and anything on a phone-sized screen.
- The page is a model, not Live: no warp, its own crossfade curve, and songs that always fit. It teaches timing and order. The ear part needs the rig.

## Track B. Two gaps that need a change to the Set writer

### B1. The headphone cue comes up on the speakers

Every Set the app writes has Cue Out on 1/2. Until Cue Out is set to 3/4 and the Solo switch is clicked to Cue, a Solo button on the APC40 either silences the rest of the room or plays the cue through the speakers. That has to be redone after every **Open in Live**, because each one writes a fresh Set. Lesson 8 depends on it.

- **A (recommended): the writer emits Cue Out 3/4 and the switch on Cue.** One Save As from Live with both set shows the exact values (the method that settled `als-clip-elements.md`). On a Mac with no 3/4 output, a cue would be silent; that Mac is not the rig.
- **B: leave the writer alone, keep the runbook step.** Done now as the stopgap: the practice page, the course and `session-1.md` all say to check both after every Open in Live. It will be forgotten once, in front of people.

Cost of A: two values in the writer, one test, one Live check logged in `live-compat.md`. Old Sets are unaffected.

### B2. No filter

The filter sweep is one of the course's four moves and the rig cannot do it.

**Where it goes:** an **Auto Filter on each of the eight stem tracks**, as an insert. Live's own stock preset is the `AutoFilter2` device (the template's own version, `12.0_12402`), and it has a single DJ-style control (`Filter_DjControl`, -1 to 1). Which `Filter_Type` value selects that mode is not known yet.

Rejected: a filter on a send (cannot cut, see above); EQ Three on each stem (the stems are already the bands); one filter per deck on a group track (a group is a track, so it would take a pad column and break the eight-column layout).

**Which knob moves it** is the open question, and it is a hardware question:

- **A (recommended if the Set can carry it): the eight top knobs in User mode, one per stem column.** Always live, no selecting first, and it sits above the fader of the same stem. Sends mode stays one button away for reverb and delay. Needs the MIDI mapping written into the Set, and nobody has looked at how Live stores one.
- **B: the eight Device Control knobs, which follow the selected track.** No mapping to write. But it is two steps (Track Select, then turn), one stem at a time, and which knob lands on which filter parameter is unknown until it is tried.
- **C: no filter.** The ladder's twelve lessons do not need one, and course lesson 6.5 now teaches three ways to build tension without it.

The order: first the experiment in "First session on the rig" (item 9, by hand, no code), then the emission, then a Live check logged in `live-compat.md`.

## Track C. Controls that cannot work

The HPF, REV, DLY and Riser buttons, the `/ableton/fx/*` routes and `discover_fx_tracks` are dead for every Set the app writes.

- **A (recommended): remove all of it.** You asked for the hardware to drive. Reverb and delay are already on the APC40's Sends knobs (course lesson 6.4), and the filter belongs on a knob (B2).
- **B: keep REV and DLY and point them at the stock returns by send number** (0 and 1 on a deck's four stem tracks), which needs no discovery. Remove HPF and Riser.
- **C: leave them greyed out.** They read as "set this up", and the setup cannot work.

Cost of A: four buttons, the routes, the discovery code and their tests.

**Built 2026-12-14 (option A).** Gone from the app: the HPF, REV and DLY buttons on each deck, the Riser column between the decks, the poll of `/ableton/fx/state` every two seconds, and four client functions with their type. Gone from the backend: the six `/ableton/fx/*` routes and the bridge's whole effects section (`discover_fx_tracks` and fifteen more methods, 366 lines). The two decks now always sit side by side with Play, Stop and PFL. One thing stays: the OSC client's one-line `set_track_send`. Nothing calls it now, like fifteen other calls in that file, which is a general wrapper around AbletonOSC. `fx-phase-1-runbook.md` and `hardware-fx-runbook.md` say at the top that the app side is gone.

## Track D. The app does not see your hands

The Booth already follows pads, pages, the deck play buttons and the crossfader. Until D1 was built it did not follow faders or Track Activators.

- **D1 (recommended now): count a stem as sounding only when its fader is up and its track is on.** Today a stem whose fader is at zero still counts as playing, so the recs are scored against a combination you are not hearing, and a fader-only bass swap is invisible. Subscribing to `volume` makes the existing `track_volumes` field true; `mute` adds one field to the state.
- **D2 (later): a take log.** While recording, keep a time-stamped list of what started, stopped and moved. Then the app can grade a real take by the rules the practice page uses: one bassline, changes on the one, no hole.
- **D3 (later): a phrase clock in the Booth.** Eight pips for the bars of the phrase, counted from the oldest playing clip. The practice page has it; the Booth only pulses on the beat.
- **D4 (later): "Show me" on the real rig.** The app plays a lesson's script in Live so the real pads light up in order.

`LEARNING.md` says no new features before the first play-out. D1 is a correctness fix. D2 to D4 are features, and the recommendation is to hold them until lessons 1 to 8 have been passed on the rig.

### D1 as built (2026-12-14)

- **Backend.** When the bridge takes on the deck columns it asks Live to report each one's fader (`/live/track/start_listen/volume`) and Track Activator (`/live/track/start_listen/mute`). Both listeners are in upstream AbletonOSC; no patch. `track_volumes` in the state is now filled (track index to 0..1, where 0.85 is 0 dB). One field is new, `muted_kinds`: the deck columns whose track is off, in deck order, the same shape as `soloed_kinds`. It is in `/ableton/state`, on the WebSocket and in `AbletonStateOut`.
- **One rule in the app**, `companion-app/src/lib/heard.ts` (it replaces `lib/crossfader.ts`). A column is not heard when its track is off, when its fader is at or below 0.05, or when its deck is fully behind the crossfader (0.95 or more toward the other side). Anything Live has not reported counts as heard, so an old backend or a column outside the deck map changes nothing.
- **Three places use it:** the stems the recs are scored against (`useColumnRecs`), the key in the top strip (`MasterStrip`), and which song leads and so gets written to the play log (`useNowPlayingTrack`).
- **Not asked for, added:** each column chip above the pads says why its column is left out, in one word in place of its name: `off`, `down` or `behind`. Without it the recs would change with nothing on screen to say why.
- **A second bug, found on the way and fixed:** the recs counted every stem cell in a row as playing as soon as any pad in that row played. A stem now counts only when its own column is playing that cell.

What it cannot see:

- **Solo-in-place.** With Live's switch on Solo instead of Cue, a Solo silences every other column. Live does not report that switch over OSC, so those columns still count as heard. B1 would make Cue the state every Set opens in.
- **A fader that is low and not at the bottom.** Above 0.05 a column counts in full. The rule is on or off, with no weighting.
- **A deactivated clip.** In a prepared Set the original record's clip is written deactivated, on a track that is on. Launched with its row it is silent, yet the app takes it as playing (read from the code; not watched in Live). It adds no stems to the recs. But a song whose four stems are all left out is still listed as playing through it, and when no stem of any song is heard, that song is taken as the one playing and its key is the one shown. D1 did not change this; reading each clip's own on/off state from Live would close it.

What was checked:

- Tests: `pytest` 1077 passed. The app: 361 tests in 43 files passed, and `tsc` is clean. Taking the fader and Track Activator lines out of `heard.ts` fails three tests; counting by row again fails the rec test.
- **Against Live 12.4.1 on the MacBook** (audio off, an untitled Set, an empty scratch library, nobody at the rig): the bridge added its ten deck tracks, and Live reported all ten faders at 0.85 and the two Mix tracks the bridge switches off. Faders, a Track Activator and the crossfader were then set over OSC, as stand-ins for the APC40, with the backend and the Booth running. The Booth wrote `down` at fader 0 and 0.04 and nothing at 0.06; `off` while the track was off; `behind` on deck B's chips at crossfader -1 and on deck A's at 0.96, and nothing at 0.9. The app made no request to `/ableton/fx`. The row is in `live-compat.md`.
- **Not checked:** anything with a song playing. The chips were watched against Live; the recs, the key and the play log were checked only in the app's tests, against a pretend Live. The APC40's own faders and buttons were not used: that is item 7 of the first session on the rig.

## Track E. Repo and docs (done, or yours to do)

Done in the working tree:

- Course: lessons 2.2, 3.3, 4.1, 4.2, 5.1, 6.1 to 6.5 and 9.1 corrected against the code (the prepared Set and Open in Live, rows as sections, what a pad does when pressed twice, pad colours, the record button, sends, the Mac mini). 6.4 and 6.5 were rewritten: they taught the filter-on-a-send setup.
- `docs/session-1.md` recut around a prepared Set and the first four lessons. `LEARNING.md`: the ladder in place of the phase table, a current runbook, a dated entry.
- `docs/api.md` and `docs/dj_ux_flow.md`: the volume and bar-counter claims. `fx-phase-1-runbook.md` flagged. `docs/dev.md` documents the course folder and its copy in the app, which nothing did before.

Yours to do, on the MacBook this was written on (the rig may differ, and `dance doctor` there will say):

- The main checkout at `~/git/dance` is 122 commits behind `origin/main`.
- `dance doctor` fails: the database is one migration behind. It also warns that yt-dlp is 272 days old and that Live here (12.4.1) is newer than the template.

## Order of work

1. **First session on the rig** (below). No code. It answers the open questions in B1 and B2 and ticks Phase 0.
2. B1, the cue.
3. D1, faders and activators. **Done 2026-12-14.**
4. B2, the filter, in the shape the experiment supports.
5. C, the cleanup. **Done 2026-12-14.**
6. D2 to D4, after the first play-out.

## Decisions for you

1. **B1:** write Cue Out 3/4 and the Cue switch into every Set? Recommended: yes.
2. **B2:** a filter per stem on the top knobs (recommended, if the Set can carry the mapping), on the Device Control knobs, or no filter?
3. **C:** remove the four FX buttons and their routes (recommended), keep REV and DLY on the stock returns, or leave them? **Answered 2026-12-14: remove. Built.**
4. **D1:** make faders and Track Activators count in what the app thinks is sounding? Recommended: yes. **Answered 2026-12-14: yes. Built.**
5. **D2 to D4:** hold until after the first play-out (recommended), or build now?

## First session on the rig

About 90 minutes. Write each answer in `docs/live-compat.md`; items 1 to 8 have never been done by anyone.

1. **Sound.** Set view, two songs, Open in Live, press a pad. Sound from the Edifiers? (Phase 0.)
2. **Pad colours.** Are the five rows violet, yellow, red, blue, red? Is a silent pad visibly darker? Does a playing pad pulse green and a waiting one blink?
3. **Loops.** Does a drums pad loop land on the bar, by ear, after four times round?
4. **Pages.** With Bank on, does the down arrow move one page? Does holding Shift show the map?
5. **Cue.** Before touching anything, what do Cue Out and the Solo switch show in the new Set? Then set 3/4 and Cue: does Solo on one column reach the headphones only?
6. **Sends.** Press Sends, turn knob 3 with a vocal playing: reverb? Hold Sends and press Track Select 2: delay?
7. **Faders and Track Activators in the app (D1).** With the Booth open: pull fader 2 to the bottom. Does chip 2 above the pads say `down`, and does the word go when the fader comes up? Press the Track Activator of column 3: `off`? Crossfader all the way to A: `behind` on chips 5 to 8? Then with two songs playing, pull one song's four faders down: do the recs change, and does the key in the top strip follow the other song?
8. **Record.** The app's record button for 30 seconds. Is there a clip on the Recorder track, and does it play back?
9. **The filter experiment (for B2).** Drop an Auto Filter on Drums A and pick its DJ mode. Select the track on the APC40: which Device Control knob moves the sweep? Press User and MIDI-map top knob 1 to it. Then File, Save Live Set As, anywhere outside `~/Music/Dance/Sets/`, and keep the file: it shows how Live stores the device, the mode and the mapping.
10. **The practice page on the APC40.** Quit Live, open the page's "Use the real APC40", and follow its five steps.
11. **Lessons 1 to 4**, the "Then on the rig" steps.

## Migration cost

- Tracks A and E: none. New files and doc edits. No schema, API or `.als` change.
- B1 and B2: writer emission. Each needs a Live check and a row in `live-compat.md`. Sets written earlier keep working and keep their old behaviour.
- C (done): removed routes and buttons. Nothing else called them.
- D1 (done): no new route and no schema change. `track_volumes` is populated; one field, `muted_kinds`, was added to the state. An app talking to an older backend sees neither and treats every column as heard.

## Not in scope

Beatmatching by ear (Live warps every clip to one tempo), scratching, a second controller, any Bluetooth or network audio, and the recommender's scoring.
