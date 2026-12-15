/* The practice ladder: twelve short lessons, each one new thing.
 *
 * A lesson is a starting state, a goal, a list of checks read off the tape,
 * a hint for the guided run, and two scripts: `demo` is what "Show me" plays,
 * `solution` is a full passing take (the tests run it to prove the checks can
 * be passed and that "Show me" never demonstrates a failing move).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory(require("./practice-engine.js"));
  else root.PracticeLessons = factory(root.PracticeEngine);
})(typeof self !== "undefined" ? self : this, function (E) {
  "use strict";

  const DA = 0, BA = 1, VA = 2, MA = 3, DB = 4, BB = 5, VB = 6, MB = 7;
  const INTRO = 0, BUILD = 1, DROP = 2, BREAK = 3, LAST = 4;
  const ROW_NAMES = ["intro", "build", "drop", "breakdown", "last drop"];
  const COL_NAMES = ["Drums A", "Bass A", "Vocals A", "Melody A", "Drums B", "Bass B", "Vocals B", "Melody B"];

  const SONGS = {
    night: { title: "Night Drive", note: "the original", key: "A minor", camelot: "8A" },
    night_remix: { title: "Night Drive (Remix)", note: "same key and hook, new drums and bass", key: "A minor", camelot: "8A" },
    low_tide: { title: "Low Tide", note: "another song, neighbouring key", key: "E minor", camelot: "9A" },
    glass: { title: "Glass", note: "another song, clashing key", key: "B♭ minor", camelot: "3A" },
  };
  // Songs go to alternate decks in plan order, two to a page, as in a Set written by the app.
  const PAIR = { pages: [{ a: "night", b: "night_remix" }, { a: "low_tide", b: null }] };
  const CUE = { pages: [{ a: "night", b: "glass" }, { a: null, b: "low_tide" }] };

  function rowPlaying(side, row, startBar) {
    const first = side === "a" ? 0 : 4;
    return [0, 1, 2, 3].map((i) => ({ col: first + i, row: row, page: 0, startBar: startBar || 0 }));
  }
  function plural(n, word) {
    return n + " " + word + (n === 1 ? "" : "s");
  }
  function where(b) {
    return "bar " + b.pb + ", beat " + (b.beat + 1);
  }
  function check(label, done, detail) {
    return { label: label, done: !!done, detail: detail || "" };
  }
  function twoBassBars(bars) {
    return E.countBars(bars, (b) => b.aud[BA] && b.aud[BB]);
  }
  function twoVocalBars(bars) {
    return E.countBars(bars, (b) => b.aud[VA] && b.aud[VB]);
  }
  function holeBars(bars) {
    return E.countBars(bars, (b) => !(b.aud[BA] || b.aud[BB]) || !(b.aud[DA] || b.aud[DB]));
  }
  function pad(c, r) {
    return "pad-" + c + "-" + r;
  }

  const LESSONS = [
    // ── 1 ──────────────────────────────────────────────────────────────────
    {
      id: "make-sound",
      title: "Make sound",
      minutes: 10,
      goal: "Start and stop pads, move a fader and the crossfader, and find out what Play does.",
      why: "Every later lesson is these six controls in a different order. Nothing here can go wrong: pads wait for the next bar line, so the beat never breaks.",
      steps: [
        "Press any lit pad on Deck A. It blinks, then starts on the next bar.",
        "Press a Scene Launch button (right of a row) to start the whole row.",
        "Pull a fader to the bottom and bring it back. Faders do not wait for anything.",
        "Press the Clip Stop button under a column. It also waits for the bar.",
        "Slide the crossfader to B: Deck A leaves the room. Bring it back.",
        "Press Play. Everything stops. Press it again. On stage, leave Play alone.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0 };
      },
      evaluate: function (ctx) {
        const ev = ctx.tape.events;
        const sceneAt = ev.findIndex((e) => e.type === "scene");
        let faderDone = false, xfDone = false, resumed = false;
        const low = {};
        let atB = false, paused = false;
        ev.forEach((e) => {
          if (e.type === "fader") {
            if (e.value <= 0.05) low[e.col] = true;
            else if (e.value >= 0.6 && low[e.col]) faderDone = true;
          } else if (e.type === "xf") {
            if (e.value >= 0.95) atB = true;
            else if (e.value <= 0.5 && atB) xfDone = true;
          } else if (e.type === "transport") {
            if (!e.playing) paused = true;
            else if (paused) resumed = true;
          }
        });
        return {
          checks: [
            check("Start a pad", ev.some((e) => e.type === "land")),
            check("Start a whole row with Scene Launch", sceneAt >= 0 && ev.slice(sceneAt).some((e) => e.type === "land")),
            check("Fader to the bottom and back up", faderDone),
            check("Stop a column with its Clip Stop button", ev.some((e) => e.type === "stop")),
            check("Crossfader all the way to B and back", xfDone),
            check("Press Play to pause everything, then again to carry on", resumed),
          ],
          failed: null,
        };
      },
      hint: function (ctx) {
        const done = ctx.result.checks.map((c) => c.done);
        const st = ctx.engine.state;
        const playing = st.cols.findIndex((col, c) => col.clip && E.hasContent(c, col.clip.row));
        if (!done[0]) return { text: "Press a lit pad on Deck A.", targets: [pad(MA, INTRO), pad(DA, INTRO)], now: true };
        if (!done[1]) return { text: "Press the Scene Launch button beside the drop row.", targets: ["scene-" + DROP], now: true };
        if (!done[2]) return { text: "Pull this fader to the bottom, then push it back up.", targets: ["fader-" + Math.max(playing, 0)], now: true };
        if (!done[3]) return { text: "Press Clip Stop under a column that is playing.", targets: ["stop-" + Math.max(playing, 0)], now: true };
        if (!done[4]) return { text: "Crossfader to B and back to A.", targets: ["xf"], now: true };
        if (!done[5]) return { text: "Press Play, hear everything stop, press it again.", targets: ["play"], now: true };
        return { text: "That is every control you need for the next ten lessons.", targets: [], now: false };
      },
      demo: [
        { at: [0, 1], run: ["press", MA, INTRO], say: "A pad: it blinks, then starts on the next bar line." },
        { at: [2, 0], run: ["press", DA, INTRO], say: "Another pad. Same wait." },
        { at: [4, 0], run: ["scene", DROP], say: "Scene Launch: the whole drop row at once." },
        { at: [6, 0], run: ["setFader", VA, 0], say: "Vocal fader down. No waiting: faders act now." },
        { at: [7, 0], run: ["setFader", VA, 0.8], say: "And back." },
        { at: [8, 0], run: ["stop", VA], say: "Clip Stop under the vocal: it stops on the next bar." },
        { at: [10, 0], run: ["setCrossfader", 1], say: "Crossfader to B: Deck A leaves the room. You hear Deck B, which the Scene Launch also started." },
        { at: [11, 0], run: ["setCrossfader", 0], say: "Back to A." },
        { at: [12, 0], run: ["pauseResume"], say: "Play pauses everything. Not a button for a set." },
      ],
      rig: {
        steps: [
          "In the Set view queue two songs in the Song column (an original and its remix if you have a pair), then press Open in Live.",
          "Page 1 is lit: Deck A's song on columns 1 to 4, Deck B's on 5 to 8, five rows for the five cues.",
          "Press a pad, then the Clip Stop button under it. Press a Scene Launch button.",
          "Faders 1 to 4 are Deck A's drums, bass, vocals, melody. Faders 5 to 8 are Deck B's.",
          "On Live's Main track set Cue Out to 3/4 and click the Solo switch so it reads Cue. A Set the app writes comes up with Cue Out on 1/2, the speakers, so do this after every Open in Live.",
          "Now a column's Solo button sends it to the headphones and leaves the speakers alone. Try it on one column before you rely on it.",
          "Tick Phase 0 in LEARNING.md and record one minute.",
        ],
        pass: "You heard the speakers and the headphones, and the pads were lit in section colours.",
      },
    },

    // ── 2 ──────────────────────────────────────────────────────────────────
    {
      id: "land-on-the-one",
      title: "Land on the one",
      minutes: 10,
      goal: "Change the Drums A pad so that the new one starts on bar 1 of a phrase, five times in a row.",
      why: "A pad starts on the next bar, whichever bar that is. Bar 1 of the phrase is your job: press during bar 8. This is the one timing skill the rig leaves to you.",
      steps: [
        "Count the phrase: eight bars, then it turns over.",
        "During bar 8, press a different pad in the Drums A column.",
        "It lands on bar 1. Do it five times in a row.",
        "Then turn the guides off and do it by counting.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0, playing: rowPlaying("a", INTRO, 0) };
      },
      evaluate: function (ctx) {
        let streak = 0, miss = null;
        E.lands(ctx.tape, (e) => e.col === DA && e.from !== e.row).forEach((e) => {
          if (e.pb === 1) streak += 1;
          else {
            streak = 0;
            miss = e;
          }
        });
        const detail = Math.min(streak, 5) + " of 5" + (miss && streak < 5 ? " · the last miss started on bar " + miss.pb : "");
        return { checks: [check("Five changes in a row start on bar 1", streak >= 5, detail)], failed: null };
      },
      hint: function (ctx) {
        const clip = ctx.engine.state.cols[DA].clip;
        const target = clip && clip.row === DROP ? INTRO : DROP;
        const pb = ctx.engine.phraseBar();
        if (ctx.engine.state.cols[DA].queued) return { text: "Queued. It starts on the next bar line.", targets: [], now: false };
        if (pb === 8) return { text: "Bar 8: press it now.", targets: [pad(DA, target)], now: true };
        return { text: "This is bar " + pb + ". Wait for bar 8.", targets: [pad(DA, target)], now: false };
      },
      demo: [
        { at: [7, 1], run: ["press", DA, DROP], say: "Pressed in bar 8. It waits for the bar line and starts on bar 1." },
        { at: [15, 1], run: ["press", DA, INTRO], say: "Again in bar 8: back to the intro drums, on the one." },
      ],
      solution: [
        { at: [7, 1], run: ["press", DA, DROP] },
        { at: [15, 1], run: ["press", DA, INTRO] },
        { at: [23, 1], run: ["press", DA, DROP] },
        { at: [31, 1], run: ["press", DA, LAST] },
        { at: [39, 1], run: ["press", DA, DROP] },
      ],
      rig: {
        steps: [
          "Start a song's intro row. Count its phrases out loud.",
          "During bar 8, press the drums pad on the drop row.",
          "Five in a row, with the laptop screen out of sight.",
        ],
        pass: "Five drops in a row start where the phrase turns over.",
      },
    },

    // ── 3 ──────────────────────────────────────────────────────────────────
    {
      id: "your-own-breakdown",
      title: "Your own breakdown",
      minutes: 10,
      goal: "Take the drums and the bass out for exactly one phrase with the faders, and bring them back on the one.",
      why: "Faders are not held to the bar, so they are the real instrument. Eight bars without a kick, then the kick back on bar 1, is the oldest trick there is, and it is all in your hands.",
      steps: [
        "As bar 8 ends, pull faders 1 and 2 (Drums A, Bass A) to the bottom.",
        "Count eight bars. The vocal and the melody keep going.",
        "As bar 8 ends again, push both back up so the kick lands on bar 1.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const beats = ctx.tape.beats;
        const runs = E.beatRuns(ctx.tape, (b) => !b.aud[DA] && !b.aud[BA]).filter((r) => r.len >= 4);
        const last = runs[runs.length - 1];
        let leftOk = false, lengthOk = false, backOk = false, bedOk = false;
        let leftDetail = "", lengthDetail = "", backDetail = "";
        if (last) {
          const first = beats[last.start];
          const after = beats[last.start + last.len];
          leftOk = E.nearPhraseStart(first);
          leftDetail = leftOk ? "" : "they left on " + where(first);
          bedOk = beats.slice(last.start, last.start + last.len).every((b) => b.aud[VA] || b.aud[MA]);
          if (!last.open) {
            lengthOk = last.len >= 30 && last.len <= 34;
            lengthDetail = "out for " + plural(Math.floor(last.len / 4), "bar") + (last.len % 4 ? " and " + plural(last.len % 4, "beat") : "");
            const settled = beats.slice(last.start + last.len, last.start + last.len + 4);
            backOk = E.nearPhraseStart(after) && settled.length === 4 && settled.every((b) => b.aud[DA] && b.aud[BA]);
            backDetail = E.nearPhraseStart(after) ? "" : "they came back on " + where(after);
          } else {
            lengthDetail = "out for " + plural(Math.floor(last.len / 4), "bar") + " so far";
          }
        }
        return {
          checks: [
            check("Drums and bass leave together as the phrase turns over", leftOk, leftDetail),
            check("They stay out for one phrase (8 bars)", lengthOk, lengthDetail),
            check("They come back on bar 1", backOk, backDetail),
            check("The vocal and the melody never stop", !!last && !last.open && bedOk),
          ],
          failed: null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const pb = e.phraseBar();
        const late = pb === 8 && e.beat() >= 2;
        const out = !e.audible(DA) && !e.audible(BA);
        if (!out) return { text: late ? "Now: both faders down." : "Bar " + pb + ". Pull faders 1 and 2 down as bar 8 ends.", targets: ["fader-" + DA, "fader-" + BA], now: late };
        return { text: late ? "Now: both faders up." : "Bar " + pb + ". Hold. Bring them back as bar 8 ends.", targets: ["fader-" + DA, "fader-" + BA], now: late };
      },
      demo: [
        { at: [7, 3], run: ["setFader", DA, 0], say: "End of bar 8: drums down..." },
        { at: [7, 3], run: ["setFader", BA, 0], say: "...and bass down. The vocal and the melody carry it." },
        { at: [15, 3], run: ["setFader", DA, 0.8], say: "Eight bars later: both back up," },
        { at: [15, 3], run: ["setFader", BA, 0.8], say: "so the kick lands on bar 1." },
      ],
      rig: {
        steps: [
          "Play a song's drop row. Pull faders 1 and 2 down as a phrase ends.",
          "Count eight bars. Push them back so the kick lands on bar 1.",
          "Record three tries and listen for the one where the kick came back late.",
        ],
        pass: "On the recording the kick returns on the beat, on the first bar of a phrase.",
      },
    },

    // ── 4 ──────────────────────────────────────────────────────────────────
    {
      id: "re-edit-one-song",
      title: "Re-edit one song",
      minutes: 15,
      goal: "Play Deck A's sections in your own order: five section changes in a row, each one on bar 1.",
      why: "Five pads per song means the arrangement is yours. A breakdown can come twice, the build can lead straight back to it, the last drop can come early. One song, played like an instrument.",
      steps: [
        "Start any row with its Scene Launch button.",
        "During bar 8, launch a different row. Visit at least four sections.",
        "On your rig the vocal pad does not loop: it keeps singing through the song while the drums, bass and melody loop their section. Here every pad loops.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0 };
      },
      evaluate: function (ctx) {
        let streak = 0, miss = null;
        E.lands(ctx.tape, (e) => e.col === MA && e.from !== -1 && e.from !== e.row).forEach((e) => {
          if (e.pb === 1) streak += 1;
          else {
            streak = 0;
            miss = e;
          }
        });
        const visited = {};
        E.lands(ctx.tape, (e) => e.col === MA).forEach((e) => {
          visited[e.row] = true;
        });
        const count = Object.keys(visited).length;
        const detail = Math.min(streak, 5) + " of 5" + (miss && streak < 5 ? " · the last miss started on bar " + miss.pb : "");
        return {
          checks: [
            check("Five section changes in a row start on bar 1", streak >= 5, detail),
            check("At least four different sections", count >= 4, Math.min(count, 4) + " of 4"),
          ],
          failed: null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const clip = e.state.cols[MA].clip;
        const order = [BREAK, BUILD, DROP, BREAK, LAST, DROP, INTRO];
        const changes = E.lands(ctx.tape, (l) => l.col === MA && l.from !== -1).length;
        if (!clip) return { text: "Start a row with its Scene Launch button.", targets: ["scene-" + INTRO], now: true };
        if (e.state.cols[MA].queued) return { text: "Queued. It starts on the next bar line.", targets: [], now: false };
        const next = order[changes % order.length] === clip.row ? DROP : order[changes % order.length];
        const pb = e.phraseBar();
        return { text: pb === 8 ? "Bar 8: launch the " + ROW_NAMES[next] + " row now." : "Bar " + pb + ". Next: the " + ROW_NAMES[next] + " row, in bar 8.", targets: ["scene-" + next], now: pb === 8 };
      },
      demo: [
        { at: [0, 1], run: ["scene", INTRO], say: "Start with the intro row." },
        { at: [8, 1], run: ["scene", BREAK], say: "Bar 8: straight to the breakdown. No drums, no bass." },
        { at: [16, 1], run: ["scene", BUILD], say: "Bar 8 again: the build." },
        { at: [24, 1], run: ["scene", DROP], say: "And the drop, on the one." },
      ],
      solution: [
        { at: [0, 1], run: ["scene", INTRO] },
        { at: [8, 1], run: ["scene", BREAK] },
        { at: [16, 1], run: ["scene", BUILD] },
        { at: [24, 1], run: ["scene", DROP] },
        { at: [32, 1], run: ["scene", BREAK] },
        { at: [40, 1], run: ["scene", LAST] },
      ],
      rig: {
        steps: [
          "One song on Deck A. Play its five rows in an order the record never had.",
          "Every change during bar 8 of whatever is playing.",
          "Three minutes, recorded.",
        ],
        pass: "A three-minute take where every section change starts a phrase.",
      },
    },

    // ── 5 ──────────────────────────────────────────────────────────────────
    {
      id: "add-a-deck",
      title: "Add a deck",
      minutes: 15,
      goal: "Deck B's drums and bass replace Deck A's on the one, under A's vocal and melody. No hole, never two basslines.",
      why: "Deck B holds the remix: same key, tempo and hook. Keep one thing (the vocal and the melody) and change one thing (the groove). That is a transition.",
      steps: [
        "During bar 8 press Drums B and Bass B on the drop row.",
        "In the same bar press Clip Stop under Drums A and under Bass A.",
        "All four wait for the same bar line. Then listen for four bars.",
        "Four moves in one bar is work for two hands. On the keyboard: G and H for the pads, Shift with A and S for the two Clip Stops.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0.5, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const ld = E.lands(ctx.tape, (e) => e.col === DB).pop();
        const lb = E.lands(ctx.tape, (e) => e.col === BB).pop();
        const both = !!ld && !!lb;
        const onOne = both && ld.pb === 1 && lb.pb === 1 && ld.bar === lb.bar;
        const two = twoBassBars(bars);
        const holes = holeBars(bars);
        const held = E.tailRun(bars, (b) => b.aud[DB] && b.aud[BB] && !b.aud[DA] && !b.aud[BA] && (b.aud[VA] || b.aud[MA]));
        let landDetail = "";
        if (both && !onOne) landDetail = ld.bar !== lb.bar ? "they started on different bar lines" : "they started on bar " + ld.pb;
        return {
          checks: [
            check("Drums B and Bass B start together on bar 1", onOne, landDetail),
            check("One bassline at every moment", onOne && two === 0, two ? plural(two, "bar") + " with two basslines" : ""),
            check("No bar without drums or without bass", onOne && holes === 0, holes ? plural(holes, "bar") + " with a hole" : ""),
            check("A's vocal or melody over B's drums and bass for 4 bars", held >= 4, Math.min(held, 4) + " of 4 bars"),
          ],
          failed: two > 0 ? "Two basslines were up together." : holes > 0 ? "The drums or the bass dropped out for a bar." : both && !onOne ? "Deck B started in the middle of the phrase." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const pb = e.phraseBar();
        if (e.audible(BB) && !e.audible(BA)) return { text: "Hold it. A's vocal and melody over B's groove.", targets: [], now: false };
        return { text: pb === 8 ? "Bar 8: all four now." : "Bar " + pb + ". In bar 8: Drums B, Bass B, and Clip Stop under Drums A and Bass A.", targets: [pad(DB, DROP), pad(BB, DROP), "stop-" + DA, "stop-" + BA], now: pb === 8 };
      },
      demo: [
        { at: [7, 0], run: ["press", DB, DROP], say: "Bar 8. Drums B..." },
        { at: [7, 1], run: ["press", BB, DROP], say: "...Bass B..." },
        { at: [7, 2], run: ["stop", DA], say: "...Clip Stop under Drums A..." },
        { at: [7, 3], run: ["stop", BA], say: "...and under Bass A. All four take effect on the same bar line." },
        { at: [9, 0], run: ["noop"], say: "The remix's groove under the original's vocal and melody." },
      ],
      rig: {
        steps: [
          "Queue an original and its remix next to each other so they share a page.",
          "Play A's drop row. In bar 8: Drums B and Bass B pads, Clip Stop under Drums A and Bass A.",
          "Record it. Listen for a bar with two basslines or none.",
        ],
        pass: "On the recording the groove changes on the one with no hole and no doubled bass.",
      },
    },

    // ── 6 ──────────────────────────────────────────────────────────────────
    {
      id: "bass-swap",
      title: "Bass swap in a long blend",
      minutes: 15,
      goal: "Bring Drums B in under Drums A for a full phrase, swap the bass on the one, then take Drums A out.",
      why: "Two drum stems can run together. Two basslines cannot. So the blend is long and the bass changes hands in a single bar line: that moment is where the song changes.",
      steps: [
        "Bar 8: press Drums B on the drop row. Both kicks now run together.",
        "Leave it for a whole phrase.",
        "Bar 8: press Bass B and Clip Stop under Bass A.",
        "A few bars later: Clip Stop under Drums A.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0.5, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const ld = E.lands(ctx.tape, (e) => e.col === DB)[0];
        const firstB = bars.find((b) => b.aud[BB]);
        const before = firstB ? bars.filter((b) => b.bar < firstB.bar) : bars;
        const together = E.countBars(before, (b) => b.aud[DA] && b.aud[DB]);
        const prev = firstB ? bars.find((b) => b.bar === firstB.bar - 1) : null;
        const swapOk = !!firstB && firstB.pb === 1 && !firstB.aud[BA] && !!prev && prev.aud[BA] && together >= 8;
        const two = twoBassBars(bars);
        const noBass = E.countBars(bars, (b) => !(b.aud[BA] || b.aud[BB]));
        const done = E.tailRun(bars, (b) => b.aud[DB] && b.aud[BB] && !b.aud[DA] && !b.aud[BA]);
        let swapDetail = "";
        if (firstB && !swapOk) swapDetail = together < 8 ? "the bass moved after only " + plural(together, "bar") + " of both drums" : firstB.pb !== 1 ? "Bass B came in on bar " + firstB.pb : "";
        return {
          checks: [
            check("Drums B start on bar 1", !!ld && ld.pb === 1, ld && ld.pb !== 1 ? "they started on bar " + ld.pb : ""),
            check("Both drums together for a full phrase before the bass moves", together >= 8, Math.min(together, 8) + " of 8 bars"),
            check("The bass changes hands on bar 1: A out, B in, same bar line", swapOk && two === 0 && noBass === 0, swapDetail),
            check("Then Drums A leave", swapOk && done >= 2, ""),
          ],
          failed: two > 0 ? "Two basslines were up together." : noBass > 0 ? "A bar went by with no bass." : ld && ld.pb !== 1 ? "Drums B started in the middle of the phrase." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const pb = e.phraseBar();
        const together = E.countBars(ctx.bars, (b) => b.aud[DA] && b.aud[DB]);
        if (!e.state.cols[DB].clip) return { text: pb === 8 ? "Bar 8: Drums B now." : "Bar " + pb + ". In bar 8: Drums B on the drop row.", targets: [pad(DB, DROP)], now: pb === 8 && !e.state.cols[DB].queued };
        if (!e.audible(BB)) {
          if (together < 7) return { text: "Two kicks, one bassline. Let it run: " + together + " of 8 bars.", targets: [], now: false };
          return { text: pb === 8 ? "Bar 8: Bass B and Clip Stop under Bass A, now." : "Bar " + pb + ". In bar 8: Bass B, and Clip Stop under Bass A.", targets: [pad(BB, DROP), "stop-" + BA], now: pb === 8 };
        }
        if (e.audible(DA)) return { text: "The bass has changed hands. Now Clip Stop under Drums A.", targets: ["stop-" + DA], now: true };
        return { text: "You are on Deck B's groove.", targets: [], now: false };
      },
      demo: [
        { at: [7, 1], run: ["press", DB, DROP], say: "Bar 8: Drums B. Two kicks together is fine." },
        { at: [10, 0], run: ["noop"], say: "A full phrase of both drums. Still one bassline: Deck A's." },
        { at: [15, 1], run: ["press", BB, DROP], say: "Bar 8: Bass B..." },
        { at: [15, 2], run: ["stop", BA], say: "...and Clip Stop under Bass A. They trade on the bar line." },
        { at: [19, 1], run: ["stop", DA], say: "Then Drums A go. The groove is Deck B's now." },
      ],
      rig: {
        steps: [
          "Same pair. Drums B in on the one and leave both kicks for a phrase.",
          "Bass B pad and Clip Stop under Bass A in the same bar 8.",
          "Record it and count the bars where you can hear two basslines. The target is none.",
        ],
        pass: "One bassline the whole way through the recording.",
      },
    },

    // ── 7 ──────────────────────────────────────────────────────────────────
    {
      id: "vocal-over",
      title: "One vocal over the other groove",
      minutes: 15,
      goal: "End with Deck A's vocal alone over Deck B's drums, bass and melody, and hold it for a phrase.",
      why: "The part people recognise stays; everything under it changes. It only works with one lead vocal at a time, so Vocals B never comes up.",
      steps: [
        "Bar 8: Drums B and Bass B in, Drums A and Bass A out (lesson 5).",
        "Next bar 8: Melody B in, Clip Stop under Melody A.",
        "Hold: Vocals A over all of Deck B, for a phrase.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0.5, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const need = [DB, BB, MB];
        const firsts = need.map((c) => E.lands(ctx.tape, (e) => e.col === c)[0]);
        const offOne = E.lands(ctx.tape, (e) => need.indexOf(e.col) >= 0 && e.pb !== 1);
        const onOne = firsts.every(Boolean) && offOne.length === 0;
        const two = twoBassBars(bars);
        const holes = holeBars(bars);
        const vox = twoVocalBars(bars);
        const held = E.tailRun(bars, (b) => b.aud[VA] && b.aud[DB] && b.aud[BB] && b.aud[MB] && !b.aud[DA] && !b.aud[BA] && !b.aud[MA] && !b.aud[VB]);
        return {
          checks: [
            check("B's drums, bass and melody each start on bar 1", onOne, offOne.length ? COL_NAMES[offOne[0].col] + " started on bar " + offOne[0].pb : ""),
            check("One bassline, and no bar without drums or bass", firsts[1] && two === 0 && holes === 0, two ? plural(two, "bar") + " with two basslines" : holes ? plural(holes, "bar") + " with a hole" : ""),
            check("One lead vocal at every moment", firsts[1] && vox === 0, vox ? plural(vox, "bar") + " with two vocals" : ""),
            check("Vocals A alone over all of Deck B for a phrase", held >= 8, Math.min(held, 8) + " of 8 bars"),
          ],
          failed: two > 0 ? "Two basslines were up together." : vox > 0 ? "Two lead vocals were up together." : holes > 0 ? "The drums or the bass dropped out for a bar." : offOne.length ? "Deck B started in the middle of the phrase." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const pb = e.phraseBar();
        if (!e.audible(BB)) return { text: pb === 8 ? "Bar 8: all four now." : "Bar " + pb + ". In bar 8: Drums B, Bass B, Clip Stop under Drums A and Bass A.", targets: [pad(DB, DROP), pad(BB, DROP), "stop-" + DA, "stop-" + BA], now: pb === 8 };
        if (!e.audible(MB) || e.audible(MA)) return { text: pb === 8 ? "Bar 8: Melody B and Clip Stop under Melody A, now." : "Bar " + pb + ". In bar 8: Melody B, and Clip Stop under Melody A.", targets: [pad(MB, DROP), "stop-" + MA], now: pb === 8 };
        return { text: "Hold it. One voice from A, everything else from B.", targets: [], now: false };
      },
      demo: [
        { at: [7, 0], run: ["press", DB, DROP], say: "Bar 8: the groove changes hands, as in lesson 5." },
        { at: [7, 1], run: ["press", BB, DROP] },
        { at: [7, 2], run: ["stop", DA] },
        { at: [7, 3], run: ["stop", BA] },
        { at: [15, 1], run: ["press", MB, DROP], say: "Next bar 8: Melody B in..." },
        { at: [15, 2], run: ["stop", MA], say: "...Melody A out. Only the vocal is left from Deck A." },
        { at: [18, 0], run: ["noop"], say: "Vocals B never came up: one lead vocal at a time." },
      ],
      rig: {
        steps: [
          "Same pair, or any two songs in the same or a neighbouring key.",
          "Move the groove, then the melody, one phrase apart. Leave Vocals B alone.",
          "Record it. If the vocal fights the new melody, the keys were too far apart.",
        ],
        pass: "A phrase of A's vocal over B's instrumental that you would not skip.",
      },
    },

    // ── 8 ──────────────────────────────────────────────────────────────────
    {
      id: "cue-first",
      title: "Cue first",
      minutes: 15,
      goal: "Hear Glass in the headphones, reject it, turn the page, hear Low Tide, and bring Low Tide to the room on the one.",
      why: "Two different songs this time. With the crossfader hard on A, nothing on Deck B reaches the speakers, so you can start it and listen in the headphones first. The key clash is caught by you, not by the room.",
      steps: [
        "Start Glass's melody on Deck B and press its Cue button. It clashes.",
        "Stop it. Turn to page 2 with the page buttons.",
        "In bar 8 start Low Tide's drums, bass and melody, and cue the melody. It fits.",
        "As a phrase ends, move the crossfader across to B.",
      ],
      setup: function () {
        return { layout: CUE, crossfader: 0, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const keyed = (b, id, list) => list.some((on, c) => on && b.song[c] === id && c % 4 !== 0);
        const glassHeard = E.countBars(bars, (b) => b.aud.some((on, c) => on && b.song[c] === "glass"));
        const glassCued = E.countBars(bars, (b) => keyed(b, "glass", b.cue));
        const firstLow = bars.find((b) => b.aud.some((on, c) => on && b.song[c] === "low_tide"));
        const lowCued = E.countBars(firstLow ? bars.filter((b) => b.bar < firstLow.bar) : bars, (b) => keyed(b, "low_tide", b.cue));
        const lowLands = E.lands(ctx.tape, (e) => e.song === "low_tide");
        const lowOff = lowLands.filter((e) => e.pb !== 1);
        const onOne = lowLands.length > 0 && lowOff.length === 0 && (!firstLow || firstLow.pb === 1);
        const two = twoBassBars(bars);
        const arrived = E.tailRun(bars, (b) => b.aud[DB] && b.aud[BB] && b.song[BB] === "low_tide" && !b.aud[DA] && !b.aud[BA] && !b.aud[VA] && !b.aud[MA]);
        let oneDetail = "";
        if (lowOff.length) oneDetail = "Low Tide started on bar " + lowOff[0].pb;
        else if (firstLow && firstLow.pb !== 1) oneDetail = "it reached the room on bar " + firstLow.pb;
        return {
          checks: [
            check("Glass in the headphones for 2 bars (bass, melody or vocal)", glassCued >= 2, Math.min(glassCued, 2) + " of 2 bars"),
            check("Glass never reaches the speakers", glassCued >= 2 && glassHeard === 0, glassHeard ? plural(glassHeard, "bar") + " in the room" : ""),
            check("Low Tide in the headphones for 2 bars before the room hears it", lowCued >= 2, Math.min(lowCued, 2) + " of 2 bars"),
            check("Low Tide starts on bar 1, and reaches the room on bar 1", onOne && !!firstLow, oneDetail),
            check("Low Tide alone in the room for 4 bars", arrived >= 4 && two <= 1, Math.min(arrived, 4) + " of 4 bars"),
          ],
          failed: glassHeard > 0 ? "Glass reached the speakers." : two > 1 ? "Two basslines were up together for more than a bar." : lowOff.length ? "Low Tide started in the middle of the phrase." : firstLow && firstLow.pb !== 1 ? "Low Tide reached the room in the middle of the phrase." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const st = e.state;
        const pb = e.phraseBar();
        const res = ctx.result.checks;
        const glassOn = st.cols.some((col, c) => col.clip && e.songAt(col.clip.page, c) === "glass");
        const lowOn = st.cols[MB].clip && e.songAt(st.cols[MB].clip.page, MB) === "low_tide";
        if (!res[0].done) {
          if (!glassOn) return { text: "The crossfader is hard on A, so Deck B is silent in the room. Start Glass's melody.", targets: [pad(MB, DROP)], now: st.page === 0 };
          if (!st.cols[MB].cue) return { text: "Press Cue on Melody B to hear it in the headphones.", targets: ["cue-" + MB], now: true };
          return { text: "Listen: two melodies a semitone apart. That is a key clash.", targets: [], now: false };
        }
        if (glassOn) return { text: "Reject it: Clip Stop under Melody B.", targets: ["stop-" + MB], now: true };
        if (st.page === 0 && !lowOn) return { text: "Turn to page 2.", targets: ["page-1"], now: true };
        if (!lowOn) return { text: pb === 8 ? "Bar 8: Low Tide's drums, bass and melody, now." : "Bar " + pb + ". In bar 8: Drums B, Bass B and Melody B on the drop row.", targets: [pad(DB, DROP), pad(BB, DROP), pad(MB, DROP)], now: pb === 8 };
        if (!res[2].done) {
          if (!st.cols[MB].cue) return { text: "Cue Melody B.", targets: ["cue-" + MB], now: true };
          return { text: "Listen: neighbouring keys. It sits.", targets: [], now: false };
        }
        if (st.crossfader < 0.95) return { text: pb === 8 && e.beat() >= 2 ? "Now: crossfader across to B." : "Bar " + pb + ". As bar 8 ends, move the crossfader across to B.", targets: ["xf"], now: pb === 8 && e.beat() >= 2 };
        return { text: "Low Tide has the room.", targets: [], now: false };
      },
      demo: [
        { at: [1, 0], run: ["press", MB, DROP], say: "Crossfader hard on A: Deck B is silent in the room. Start Glass's melody." },
        { at: [2, 1], run: ["setCue", MB, true], say: "Cue: only the headphones hear it. A semitone off. No." },
        { at: [5, 0], run: ["stop", MB], say: "Stop it." },
        { at: [5, 1], run: ["setCue", MB, false] },
        { at: [6, 0], run: ["setPage", 1], say: "Page 2: Low Tide is on Deck B there." },
        { at: [7, 0], run: ["press", DB, DROP], say: "Bar 8: its drums, bass and melody, still silent in the room." },
        { at: [7, 1], run: ["press", BB, DROP] },
        { at: [7, 2], run: ["press", MB, DROP] },
        { at: [8, 1], run: ["setCue", MB, true], say: "Cue. Neighbouring keys: this one fits." },
        { at: [15, 0], run: ["setCue", MB, false] },
        { at: [15, 3], run: ["setCrossfader", 1], say: "As the phrase ends: crossfader to B. Low Tide takes the room on the one." },
      ],
      rig: {
        steps: [
          "Two songs that are not versions of each other. Crossfader hard on the playing deck.",
          "Check Live's Main track first: Cue Out on 3/4 and the Solo switch reading Cue. A new Set comes up with neither.",
          "Start the other deck's pads on the one and press Solo on its columns.",
          "Decide in the headphones. If it clashes, stop it and try the next song.",
        ],
        pass: "You rejected one song in the headphones before the speakers ever played it.",
      },
    },

    // ── 9 ──────────────────────────────────────────────────────────────────
    {
      id: "breakdown-handover",
      title: "Hand over in the breakdown",
      minutes: 15,
      goal: "Take Deck A to its breakdown on the one. One phrase later, Deck B's drop lands on the one and takes the room.",
      why: "A breakdown has no drums and no bass, so there is nothing to collide with. The room is waiting for a drop anyway: give it the other song's.",
      steps: [
        "Crossfader is hard on A. In bar 8 launch the breakdown row.",
        "In bar 8 of the breakdown press Drums B, Bass B and Melody B on the drop row.",
        "On the downbeat, crossfader across to B.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0, playing: rowPlaying("a", DROP, 0) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const brk = E.lands(ctx.tape, (e) => e.col === MA && e.row === BREAK && e.from !== BREAK)[0];
        const s1 = brk ? brk.bar : null;
        const drops = s1 === null ? [] : E.lands(ctx.tape, (e) => (e.col === DB || e.col === BB) && (e.row === DROP || e.row === LAST) && e.bar > s1);
        const ld = drops.find((e) => e.col === DB);
        const lb = drops.find((e) => e.col === BB);
        const s2 = ld && lb && ld.bar === lb.bar ? ld.bar : null;
        const dropOk = s2 !== null && ld.pb === 1 && (s2 - s1 === 8 || s2 - s1 === 16);
        const hole = s1 === null ? [] : bars.filter((b) => b.bar >= s1 && (s2 === null || b.bar < s2));
        const holeOk = hole.length > 0 && hole.every((b) => !b.aud[DA] && !b.aud[BA] && !b.aud[DB] && !b.aud[BB] && (b.aud[MA] || b.aud[VA]));
        const after = s2 === null ? [] : bars.filter((b) => b.bar >= s2);
        const arrived = after.length >= 4 && after.slice(0, 4).every((b, i) => b.aud[DB] && b.aud[BB] && (i === 0 || (!b.aud[MA] && !b.aud[VA])));
        let dropDetail = "";
        if (ld && lb && !dropOk) dropDetail = ld.bar !== lb.bar ? "Drums B and Bass B started on different bar lines" : ld.pb !== 1 ? "the drop started on bar " + ld.pb : "the drop came " + plural(s2 - s1, "bar") + " after the breakdown began";
        const lateDrop = !!ld && !!lb && !dropOk;
        return {
          checks: [
            check("Deck A's breakdown starts on bar 1", !!brk && brk.pb === 1, brk && brk.pb !== 1 ? "it started on bar " + brk.pb : ""),
            check("No drums and no bass during the breakdown", s2 !== null && holeOk, ""),
            check("Deck B's drop starts on bar 1, one or two phrases later", dropOk, dropDetail),
            check("Deck B has the room from its first bar, and Deck A is gone a bar later", arrived, ""),
          ],
          failed: brk && brk.pb !== 1 ? "The breakdown started in the middle of the phrase." : lateDrop ? "The drop missed the phrase." : s2 !== null && !holeOk ? "Drums or bass leaked into the breakdown." : after.length >= 4 && !arrived ? "The crossfader was late: the drop landed where the room could not hear it." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const pb = e.phraseBar();
        const inBreak = e.state.cols[MA].clip && e.state.cols[MA].clip.row === BREAK;
        const bDrop = e.state.cols[DB].clip && e.state.cols[DB].clip.row !== BREAK;
        if (!inBreak && !bDrop) return { text: pb === 8 ? "Bar 8: the breakdown row, now." : "Bar " + pb + ". In bar 8: Scene Launch beside the breakdown row.", targets: ["scene-" + BREAK], now: pb === 8 };
        if (!bDrop) {
          const queued = e.state.cols[DB].queued && e.state.cols[BB].queued;
          if (queued) return { text: "On the downbeat: crossfader across to B.", targets: ["xf"], now: e.beat() >= 2 };
          return { text: pb === 8 ? "Bar 8: Drums B, Bass B, Melody B on the drop row, then the crossfader." : "Bar " + pb + " of the breakdown. In bar 8: Deck B's drop pads, then the crossfader to B.", targets: [pad(DB, DROP), pad(BB, DROP), pad(MB, DROP)], now: pb === 8 };
        }
        if (e.state.crossfader < 0.95) return { text: "Crossfader to B.", targets: ["xf"], now: true };
        return { text: "The drop was Deck B's.", targets: [], now: false };
      },
      demo: [
        { at: [7, 1], run: ["scene", BREAK], say: "Bar 8: the breakdown row. Drums and bass drop away on the one." },
        { at: [10, 0], run: ["noop"], say: "Eight bars of melody and vocal. The room waits for a drop." },
        { at: [15, 0], run: ["press", DB, DROP], say: "Bar 8 of the breakdown: Deck B's drop pads..." },
        { at: [15, 1], run: ["press", BB, DROP] },
        { at: [15, 2], run: ["press", MB, DROP] },
        { at: [15, 3], run: ["setCrossfader", 1], say: "...and the crossfader to B on the downbeat. The drop is the remix's." },
      ],
      rig: {
        steps: [
          "Crossfader on the playing deck. Launch its breakdown row in bar 8.",
          "Count the breakdown. In its last bar press the other deck's drop pads.",
          "Crossfader across on the downbeat. Record it.",
        ],
        pass: "On the recording the other song's drop lands exactly where this song's would have.",
      },
    },

    // ── 10 ─────────────────────────────────────────────────────────────────
    {
      id: "rescue",
      title: "Rescue",
      minutes: 10,
      goal: "Two songs are fighting: two basslines, two vocals, out of phase. Make it clean within 8 bars and keep it clean for 8 more.",
      why: "It will go wrong in front of people. The fastest way out is one hand on the crossfader; you fix the other deck afterwards, in silence. Knowing that takes the fear out of the rest.",
      steps: [
        "Crossfader hard to one side. That is the rescue: one move.",
        "Then stop the deck nobody can hear, or line it up for later.",
        "Keep the drums going the whole time.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0.5, playing: rowPlaying("a", DROP, -8).concat(rowPlaying("b", DROP, -3)) };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const clean = (b) => !(b.aud[BA] && b.aud[BB]) && !(b.aud[VA] && b.aud[VB]) && !(b.aud[MA] && b.aud[MB]) && (b.aud[DA] || b.aud[DB]);
        const first = bars.find(clean);
        const fast = !!first && first.bar <= 7;
        const held = E.tailRun(bars, clean);
        const dead = E.countBars(bars, (b) => !(b.aud[DA] || b.aud[DB]));
        return {
          checks: [
            check("Clean within 8 bars: one bassline, one vocal, one melody", fast, first ? "clean from bar " + (first.bar + 1) : ""),
            check("It stays clean for 8 bars", fast && held >= 8, Math.min(held, 8) + " of 8 bars"),
            check("The drums never stop", bars.length > 0 && dead === 0, dead ? plural(dead, "bar") + " with no drums" : ""),
          ],
          failed: dead > 0 ? "The drums stopped." : bars.length >= 8 && !fast ? "Eight bars went by with two songs fighting." : null,
        };
      },
      hint: function (ctx) {
        const e = ctx.engine;
        const x = e.state.crossfader;
        if (x > 0.05 && x < 0.95) return { text: "Crossfader hard to one side. Now.", targets: ["xf"], now: true };
        const silent = x <= 0.05 ? [DB, BB, VB, MB] : [DA, BA, VA, MA];
        if (silent.some((c) => e.state.cols[c].clip)) return { text: "Safe. Now stop the deck nobody can hear.", targets: silent.map((c) => "stop-" + c), now: false };
        return { text: "Clean. Hold it.", targets: [], now: false };
      },
      demo: [
        { at: [0, 2], run: ["noop"], say: "Two basslines, two vocals, and Deck B is three bars out of phase." },
        { at: [1, 0], run: ["setCrossfader", 0], say: "One move: crossfader hard to A. The room is clean." },
        { at: [3, 0], run: ["stop", DB], say: "Now tidy Deck B where nobody hears it." },
        { at: [3, 1], run: ["stop", BB] },
        { at: [3, 2], run: ["stop", VB] },
        { at: [3, 3], run: ["stop", MB] },
      ],
      rig: {
        steps: [
          "Make the mess on purpose: both decks' drop rows, crossfader in the middle.",
          "Crossfader hard to one side, then Clip Stop the other deck.",
          "Second way out: a Scene Launch restarts both decks' rows together, in phase.",
        ],
        pass: "You have made a mess on purpose three times and got out inside one phrase each time.",
      },
    },

    // ── 11 ─────────────────────────────────────────────────────────────────
    {
      id: "three-songs",
      title: "Three songs, one take",
      minutes: 15,
      goal: "Night Drive, then its remix, then Low Tide: each alone in the room for a phrase, in that order, with the rules kept.",
      why: "This is a miniset: three songs whose joins you have rehearsed. A set is a few of these. Low Tide is on page 2, so this is also your first page turn in the middle of a take.",
      steps: [
        "Start Night Drive. Move to the remix any way you have learned.",
        "While the remix plays, turn to page 2 and line up Low Tide on Deck A, on the one, where the room cannot hear it.",
        "Bring Low Tide in on the one.",
      ],
      setup: function () {
        return { layout: PAIR, crossfader: 0 };
      },
      evaluate: function (ctx) {
        const bars = ctx.bars;
        const solo = (b, id) => {
          let ok = true, any = false;
          b.aud.forEach((on, c) => {
            if (!on) return;
            any = true;
            if (b.song[c] !== id) ok = false;
          });
          return any && ok && (b.aud[DA] || b.aud[DB]) && (b.aud[BA] || b.aud[BB]);
        };
        const runEnd = (id, from) => {
          let run = 0;
          for (let i = from; i < bars.length; i++) {
            run = solo(bars[i], id) ? run + 1 : 0;
            if (run >= 8) return i;
          }
          return -1;
        };
        const e1 = runEnd("night", 0);
        const e2 = e1 < 0 ? -1 : runEnd("night_remix", e1 + 1);
        const e3 = e2 < 0 ? -1 : runEnd("low_tide", e2 + 1);
        const started = bars.findIndex((b) => b.aud.some(Boolean));
        const live = started < 0 ? [] : bars.slice(started);
        const two = twoBassBars(live);
        const vox = twoVocalBars(live);
        const dead = E.countBars(live, (b) => !b.aud.some(Boolean));
        const off = E.lands(ctx.tape, (e) => E.hasContent(e.col, e.row) && e.pb !== 1).length;
        return {
          checks: [
            check("Night Drive alone in the room for a phrase", e1 >= 0),
            check("Then the remix alone for a phrase", e2 >= 0),
            check("Then Low Tide alone for a phrase", e3 >= 0),
            check("At most one bar of two basslines or two vocals", e3 >= 0 && two <= 1 && vox <= 1, two + vox ? plural(two, "bar") + " of two basslines, " + plural(vox, "bar") + " of two vocals" : ""),
            check("No silence, and at most one start off the one", e3 >= 0 && dead === 0 && off <= 1, dead ? plural(dead, "bar") + " of silence" : off ? plural(off, "start") + " off the one" : ""),
          ],
          failed: two > 1 ? "Two basslines were up together for more than a bar." : vox > 1 ? "Two lead vocals were up together for more than a bar." : dead > 0 ? "The room went silent." : off > 1 ? "More than one pad started in the middle of a phrase." : null,
        };
      },
      hint: function (ctx) {
        const done = ctx.result.checks.map((c) => c.done);
        const e = ctx.engine;
        const pb = e.phraseBar();
        if (!e.state.cols[DA].clip && !done[0]) return { text: "Start Night Drive: Scene Launch beside the drop row.", targets: ["scene-" + DROP], now: true };
        if (!done[0]) return { text: "Night Drive alone for a phrase. Bar " + pb + ".", targets: [], now: false };
        if (!done[1]) {
          if (e.state.crossfader < 0.95) return { text: pb === 8 && e.beat() >= 2 ? "Now: crossfader to B." : "The remix is already running in phase on Deck B. As bar 8 ends, crossfader to B.", targets: ["xf"], now: pb === 8 && e.beat() >= 2 };
          return { text: "The remix alone for a phrase. Bar " + pb + ".", targets: [], now: false };
        }
        const low = e.state.cols[DA].clip && e.songAt(e.state.cols[DA].clip.page, DA) === "low_tide";
        if (!low) {
          if (e.state.page === 0) return { text: "Turn to page 2. Deck A is silent, so line Low Tide up there.", targets: ["page-1"], now: true };
          return { text: pb === 8 ? "Bar 8: Low Tide's four pads on Deck A, now." : "Bar " + pb + ". In bar 8: the four Deck A pads on the drop row.", targets: [pad(DA, DROP), pad(BA, DROP), pad(VA, DROP), pad(MA, DROP)], now: pb === 8 };
        }
        if (e.state.crossfader > 0.05) return { text: pb === 8 && e.beat() >= 2 ? "Now: crossfader to A." : "Bar " + pb + ". As bar 8 ends, crossfader to A.", targets: ["xf"], now: pb === 8 && e.beat() >= 2 };
        return { text: "Low Tide has the room. Hold it for a phrase.", targets: [], now: false };
      },
      demo: [
        { at: [0, 1], run: ["scene", DROP], say: "Scene Launch starts both decks' drop rows in phase. Crossfader on A: the room hears Night Drive." },
        { at: [8, 3], run: ["setCrossfader", 1], say: "As the phrase ends: crossfader to B. The remix, on the one." },
        { at: [10, 0], run: ["setPage", 1], say: "Page 2. Deck A is silent, so this is where the next song gets lined up." },
        { at: [16, 0], run: ["press", DA, DROP], say: "Bar 8: Low Tide's four pads on Deck A. Nobody hears them yet." },
        { at: [16, 1], run: ["press", BA, DROP] },
        { at: [16, 2], run: ["press", VA, DROP] },
        { at: [16, 3], run: ["press", MA, DROP] },
        { at: [24, 3], run: ["setCrossfader", 0], say: "As the phrase ends: crossfader to A. Three songs, two joins." },
      ],
      rig: {
        steps: [
          "Three songs in the Song column. The third lands on page 2, Deck A.",
          "Hold Bank and press the down arrow to turn the page; holding Shift shows the pages as a map.",
          "One take, recorded. Listen tomorrow.",
        ],
        pass: "A three-song recording you listened to the next day and wrote one line about in LEARNING.md.",
      },
    },

    // ── 12 ─────────────────────────────────────────────────────────────────
    {
      id: "twenty-minutes",
      title: "Twenty minutes on the rig",
      minutes: 20,
      manual: true,
      goal: "Play twenty minutes from a prepared Set with the screen dimmed, record it, and send it to a friend.",
      why: "The trainer cannot grade this one, and that is the point. Someone else hearing it is the pressure that makes the practice count.",
      steps: [
        "Plan about ten songs in the Set view: twice what twenty minutes needs.",
        "Rehearse the joins as minisets of three.",
        "Open in Live, press record in the app, dim the screen, play.",
        "Send the recording to one person before you listen to it yourself.",
      ],
      checklist: [
        "Planned ten songs and pressed Open in Live",
        "Rehearsed at least two minisets of three songs",
        "Played twenty minutes with the screen dimmed",
        "Recorded it",
        "Sent it to a friend",
        "Wrote the session up in LEARNING.md",
      ],
      rig: { steps: [], pass: "A twenty-minute recording somebody else has heard." },
    },
  ];

  function evaluate(lesson, engine) {
    const ctx = { tape: engine.tape, bars: E.tapeBars(engine.tape), engine: engine };
    const out = lesson.evaluate(ctx);
    out.passed = !out.failed && out.checks.every((c) => c.done);
    return out;
  }
  function hint(lesson, engine, result) {
    if (!lesson.hint) return { text: "", targets: [], now: false };
    return lesson.hint({ tape: engine.tape, bars: E.tapeBars(engine.tape), engine: engine, result: result });
  }

  // Run the script actions due at this bar and beat. `onAction` lets the page show them.
  function applyDue(engine, script, atBar, atBeat, onAction) {
    script.forEach((action) => {
      if (action.at[0] !== atBar || action.at[1] !== atBeat) return;
      const name = action.run[0];
      const args = action.run.slice(1);
      if (onAction) onAction(action);
      if (name === "noop") return;
      if (name === "pauseResume") {
        if (onAction) return; // the page pauses, waits, and resumes itself
        engine.togglePlay();
        engine.togglePlay();
        return;
      }
      engine[name].apply(engine, args);
    });
  }
  function scriptLength(script) {
    return script.reduce((last, action) => Math.max(last, action.at[0]), 0);
  }
  // Play a script with no clock and no sound. Used by the tests.
  function runScript(engine, lesson, script, tailBars) {
    engine.reset(lesson.setup());
    engine.startTransport();
    const lastBar = scriptLength(script) + (tailBars === undefined ? 12 : tailBars);
    const steps = (lastBar + 1) * E.STEPS_PER_BAR;
    for (let i = 0; i < steps; i++) {
      const info = engine.tick();
      if (info && info.beatStart) applyDue(engine, script, info.bar, Math.floor(info.stepInBar / E.STEPS_PER_BEAT));
    }
    return evaluate(lesson, engine);
  }

  return {
    LESSONS: LESSONS,
    SONGS: SONGS,
    ROW_NAMES: ROW_NAMES,
    COL_NAMES: COL_NAMES,
    evaluate: evaluate,
    hint: hint,
    applyDue: applyDue,
    scriptLength: scriptLength,
    runScript: runScript,
  };
});
