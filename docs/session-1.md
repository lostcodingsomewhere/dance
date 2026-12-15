# Session 1 — make sound, check the rig, play the first four lessons

One sitting, about 90 minutes. No planning, no recs. You leave having **heard
yourself play from the APC40**, with Phase 0 ticked in
[`../LEARNING.md`](../LEARNING.md) and the rig's open questions answered.

Read the whole thing once before you start. Then work down it with your hands.

> **Recut on 2026-12-14** around a prepared Set (Set view → **Open in Live**) and
> the practice ladder. It was written from the code and Akai's documents on a
> Mac with no rig attached. Nobody has run it yet, so where a step does not match
> what you see, the step is wrong: note it and carry on.

> **About stems drifting.** Until November every stem was warped by Live's own
> guess, and a lot of them were wrong. Since 2026-11-24 a Set and a load both
> carry the song's own grid, and Live was read back keeping it. Nobody has
> *listened* to that yet. **If a stem slides out of time, suspect the tool
> before you suspect yourself**, and look for the amber banner under the top
> strip: it names the pad. Details: [`proposals/warp-guard.md`](proposals/warp-guard.md).

---

## Before you sit down (10 min, no rig)

- [ ] Open `http://localhost:5173/course/practice.html` (the app has to be
      running: see Part 0) and do **lesson 1** and **lesson 2** with the guides
      on. They are the same moves you are about to make, with a clock that shows
      where bar 1 is.

---

## Part 0 — Bring the rig up (5 min)

- [ ] Scarlett 4i4 on, Edifiers on outs 1/2, Bose on outs 3/4, APC40 plugged in.
- [ ] Open Ableton. Preferences → Audio → In/Out both = **Scarlett 4i4 USB**.
- [ ] Preferences → Audio → Output Config → **both 1/2 and 3/4 enabled**.
- [ ] Preferences → Link/Tempo/MIDI → Control Surface = **Akai APC40 mkII**.

Two terminals:

```bash
cd ~/git/dance && source .venv/bin/activate && uvicorn dance.api:create_app --factory --host 127.0.0.1 --port 8000
```

```bash
cd ~/git/dance/companion-app && npm run dev
```

- [ ] `dance doctor` prints no **fail** line.
- [ ] `http://localhost:5173` loads and the top strip shows a green **Live** dot.

---

## Part 1 — A practice Set, and Phase 0 (10 min)

Do not skip this because it seems trivial. Everything else stands on it, and
it has been unticked since May.

- [ ] In the app, open the **Set** view and make a new set.
- [ ] ⌘K → queue **four songs** into the Song column. Pick them in the 120–129
      range. If you have an original and its remix, put them first, next to each
      other: lesson 5 wants that pair.
- [ ] Press **Open in Live**. Live opens a Set with ten tracks. Songs 1 and 2
      are **page 1** (Deck A on columns 1 to 4, Deck B on 5 to 8), songs 3 and 4
      are page 2, five rows further down.
- [ ] Press the pad in **column 1, row 3** (Deck A's drums at the drop).
- [ ] **Sound comes out of the Edifiers.** ✅ Tick Phase 0 in `LEARNING.md`.

If it does not, stop and fix it. Nothing below works without this.

---

## Part 2 — What nobody has checked yet (20 min)

Each of these has been checked by reading Live back over OSC, or not at all.
Nobody has looked or listened. Write one line per item in
[`live-compat.md`](live-compat.md): the date, Live's version, what you saw.

- [ ] **Pad colours.** Top to bottom the rows should be violet, yellow, red,
      blue, red (intro, build-up, drop, breakdown, last drop), with a darker
      shade where a stem has nothing to play. A playing pad pulses green; a pad
      waiting for the bar blinks green. Is that what you see?
- [ ] **Loops.** Let a drums pad go round four times. Does the loop land on the
      bar, or does it drift against the bass?
- [ ] **Pages.** Turn **Bank** on and press the down arrow: do the pads show
      songs 3 and 4? Hold **Shift**: do the pads turn into a map of the Set?
- [ ] **Cue, before you touch it.** On Live's Main track, what does **Cue Out**
      say, and does the switch beside the headphone knob read Solo or Cue? (The
      template says 1/2 and Solo, which would put a cue on the speakers.)
- [ ] **Cue, set up.** Set Cue Out to **3/4** and click the switch to **Cue**.
      Press **Solo** on column 5 with something playing there: Bose only, and
      the Edifiers do not change? **You have to do this after every Open in
      Live** until the writer does it for you (the plan, B1).
- [ ] **Sends.** Press **Sends**. With a vocal playing, turn top knob 3: does it
      ring with reverb? Hold Sends and press Track Select 2, turn the knob again:
      delay? Turn both back down.
- [ ] **Faders and Track Activators in the app.** In the Booth, look at the
      eight chips above the pads. Pull fader 2 to the bottom: does chip 2 say
      **down**? Push it up: gone? Press the Track Activator of column 3 (the
      numbered button above its Solo): does chip 3 say **off**? Push the
      crossfader all the way to A: do chips 5 to 8 say **behind**? A column
      that carries a word is left out of the recs, the key and the play log.
- [ ] **Record.** Click **●** in the app's top strip, play 30 seconds, click it
      again. In Live press Tab: is there a clip on the `Recorder` track, and does
      it play back what you heard?

---

## Part 3 — Lessons 1 to 4, on the rig (30 min)

One song, Deck A, columns 1 to 4. Crossfader in the middle or to the left.
Open the practice page beside you: each lesson has a **Then on the rig** card
with the steps and a line that says when you have passed.

- [ ] **1. Make sound.** Pads, a Scene Launch, a fader, Clip Stop, the
      crossfader. Pressing a playing pad starts it again. It does not stop it.
- [ ] **2. Land on the one.** Change the drums pad so the new section starts on
      bar 1 of a phrase. Press during bar 8; the pad waits for the bar line.
      Five in a row, counting out loud.
- [ ] **3. Your own breakdown.** Drums and bass faders down for exactly eight
      bars, back up on the one.
- [ ] **4. Re-edit one song.** Play its sections in your own order: five
      changes, each on bar 1.

Stop at four even if it is going well. Lessons 5 to 8 are next session, with
two decks.

---

## Part 4 — The filter experiment (10 min, optional)

This settles how the rig gets a filter (the plan, B2). No code, just looking.

- [ ] In Live, drop an **Auto Filter** on `Deck Drums A` and pick its **DJ** mode.
- [ ] Press Track Select 1 on the APC40. Turn the eight **Device Control** knobs
      on the right one at a time: which one sweeps the filter?
- [ ] Press **User**, then in Live press ⌘M, click the filter's sweep control and
      turn **top knob 1**. Press ⌘M again. Does the knob sweep it now?
- [ ] File → **Save Live Set As**, somewhere outside `~/Music/Dance/Sets/`. Keep
      that file: it shows how Live stores the device, the mode and the mapping.

---

## Part 5 — Record and close (5 min)

- [ ] **●** in the app → play five more minutes of lessons 2 to 4 → **●** again.
- [ ] Listen back to at least 2 minutes tomorrow. This is the only honest
      feedback you have in a bedroom.
- [ ] Add a dated entry to the Session log in `LEARNING.md`. Fill in **Broke:**
      honestly.
- [ ] In the ladder in `LEARNING.md`, mark what you passed on the rig.

Save your set somewhere **outside** `~/Music/Dance/Sets/` if you want to keep the
recording. The app writes its Sets there.

---

## If it goes wrong

| Symptom | Look at |
|---|---|
| Nothing plays after a pad | It waits for the bar line. If Live's transport is stopped, the first pad starts it. |
| A pad will not stop | Pads do not stop. Use the Clip Stop button under the column. |
| The pads do not line up with the decks | The arrows moved the window by one row or one column. Hold Shift and pick the page from the map. |
| Solo silences the room, or the cue is in the speakers | Cue Out is not on 3/4, or the switch reads Solo. Part 2. |
| A stem is out of time | The amber banner. [`proposals/warp-guard.md`](proposals/warp-guard.md). Not your fault. |
| The Booth says "Waiting for Ableton deck columns" | Backend running? Green Live dot? Try **↻ resync** in the top strip. |
| Live won't open the Set | `dance doctor`, then [`troubleshooting.md`](troubleshooting.md) → "Live rejects the .als entirely". |

## If the stems are unusable tonight

Fall back to whole songs, which Live warps reliably. Each deck's whole song is
on its Mix track (tracks 9 and 10, to the right of the pads), with its clips
switched off. In Live, select a Mix track's clips and press **0** to switch them
on, turn that deck's four stem tracks off with their Track Activator buttons,
and start the Mix clips with the mouse. That is two ordinary decks and a
crossfader. Lesson 2 still works; the rest need stems.

## What's deliberately not in this session

Two decks, recs, the plan grid's role columns, journey scoring. They will
still be there next week, and they make more sense once your hands know where
the one is.
