/* Practice engine: the rules of the rig, with no sound and no page.
 *
 * Eight columns in fader order (Deck A drums, bass, vocals, melody, then
 * Deck B the same), pages of five cue pads, launches and stops that wait for
 * the next bar line, faders and a crossfader that do not wait. Everything that
 * happens is written to a tape, and the lessons grade the tape.
 *
 * Differences from the real rig, on purpose: every section is 8 bars, and the
 * vocal pad loops like the others (in a Set written by the app it plays on
 * through the song).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.PracticeEngine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const ROLES = ["drums", "bass", "vocals", "other"];
  const SIDES = ["a", "b"];
  const COLS = [];
  SIDES.forEach((side) => ROLES.forEach((role) => COLS.push(role + "_" + side)));
  const ROWS = ["intro", "build", "drop", "break", "last"];
  const STEPS_PER_BEAT = 4;
  const BEATS_PER_BAR = 4;
  const STEPS_PER_BAR = STEPS_PER_BEAT * BEATS_PER_BAR;
  const BARS_PER_PHRASE = 8;
  const BEATS_PER_PHRASE = BARS_PER_PHRASE * BEATS_PER_BAR;
  // Below this level a stem counts as not heard in the room.
  const AUDIBLE = 0.12;

  // Which stems have anything to play in each section. The rest are the dim pads.
  const CONTENT = {
    drums: { intro: true, build: true, drop: true, break: false, last: true },
    bass: { intro: false, build: false, drop: true, break: false, last: true },
    vocals: { intro: false, build: true, drop: true, break: true, last: true },
    other: { intro: true, build: true, drop: true, break: true, last: true },
  };

  function clamp01(v) {
    return Math.max(0, Math.min(1, v));
  }
  function colSide(c) {
    return c < 4 ? "a" : "b";
  }
  function colRole(c) {
    return ROLES[c % 4];
  }
  function hasContent(c, row) {
    return CONTENT[colRole(c)][ROWS[row]];
  }
  function mod(n, m) {
    return ((n % m) + m) % m;
  }

  function createEngine(layout) {
    let pages = layout.pages;
    const subs = [];
    const s = {
      step: -1,
      playing: false,
      page: 0,
      crossfader: 0.5,
      cols: COLS.map(() => ({ clip: null, queued: null, fader: 0.8, cue: false, on: true })),
    };
    const tape = { events: [], beats: [] };

    function emit(type, data) {
      subs.slice().forEach((fn) => fn(type, data));
    }
    function bar() {
      return s.step < 0 ? 0 : Math.floor(s.step / STEPS_PER_BAR);
    }
    function beat() {
      return s.step < 0 ? 0 : Math.floor((s.step % STEPS_PER_BAR) / STEPS_PER_BEAT);
    }
    function songAt(page, c) {
      const p = pages[page];
      return p ? p[colSide(c)] || null : null;
    }
    function hasPad(page, c) {
      return songAt(page, c) !== null;
    }
    // The phrase follows the oldest clip still playing: that is the music the room is counting.
    function anchor() {
      let a = null;
      s.cols.forEach((col) => {
        if (col.clip && (a === null || col.clip.startBar < a)) a = col.clip.startBar;
      });
      return a;
    }
    function phraseBar(atBar) {
      const a = anchor();
      return a === null ? 0 : mod(atBar - a, BARS_PER_PHRASE) + 1;
    }
    // Constant power: with the crossfader in the middle both decks sit a little under full.
    function sideGain(side) {
      const angle = (s.crossfader * Math.PI) / 2;
      return side === "a" ? Math.cos(angle) : Math.sin(angle);
    }
    function level(c) {
      const col = s.cols[c];
      return col.on ? col.fader * sideGain(colSide(c)) : 0;
    }
    function audible(c) {
      const col = s.cols[c];
      return !!col.clip && hasContent(c, col.clip.row) && level(c) >= AUDIBLE;
    }
    function barInLoop(c, atBar) {
      const clip = s.cols[c].clip;
      return clip ? mod(atBar - clip.startBar, BARS_PER_PHRASE) : 0;
    }

    function log(type, data) {
      const e = Object.assign({ type: type, step: s.step, bar: bar(), beat: beat() }, data);
      tape.events.push(e);
      emit("event", e);
      return e;
    }
    // A drag sends many values; keep one event per control per step.
    function logValue(type, key, value) {
      const last = tape.events[tape.events.length - 1];
      if (last && last.type === type && last.col === key && last.step === s.step) {
        last.value = value;
        return;
      }
      log(type, { col: key, value: value });
    }

    function startTransport() {
      if (s.playing) return;
      s.playing = true;
      log("transport", { playing: true });
      emit("transport", true);
      emit("change");
    }
    function togglePlay() {
      if (s.playing) {
        s.playing = false;
        log("transport", { playing: false });
        emit("transport", false);
        emit("change");
      } else {
        startTransport();
      }
    }

    function press(c, row, page) {
      const onPage = page === undefined ? s.page : page;
      if (!hasPad(onPage, c)) return false;
      s.cols[c].queued = { page: onPage, row: row };
      log("press", { col: c, row: row, page: onPage });
      if (!s.playing) startTransport();
      emit("change");
      return true;
    }
    // A scene launch starts every pad in the row, and stops the columns whose slot in that row is empty.
    function scene(row) {
      const onPage = s.page;
      log("scene", { row: row, page: onPage });
      s.cols.forEach((col, c) => {
        if (hasPad(onPage, c)) col.queued = { page: onPage, row: row };
        else col.queued = col.clip ? "stop" : null;
      });
      if (!s.playing) startTransport();
      emit("change");
    }
    function stop(c) {
      const col = s.cols[c];
      if (!col.clip && !col.queued) return;
      col.queued = col.clip ? "stop" : null;
      log("stopPress", { col: c });
      emit("change");
    }
    function stopAll() {
      log("stopAll", {});
      s.cols.forEach((col) => {
        col.queued = col.clip ? "stop" : null;
      });
      emit("change");
    }
    function setFader(c, v) {
      const value = clamp01(v);
      if (Math.abs(s.cols[c].fader - value) < 1e-4) return;
      s.cols[c].fader = value;
      logValue("fader", c, value);
      emit("change");
    }
    function setCrossfader(v) {
      const value = clamp01(v);
      if (Math.abs(s.crossfader - value) < 1e-4) return;
      s.crossfader = value;
      logValue("xf", -1, value);
      emit("change");
    }
    function setCue(c, on) {
      const value = on === undefined ? !s.cols[c].cue : !!on;
      if (s.cols[c].cue === value) return;
      s.cols[c].cue = value;
      log("cue", { col: c, on: value });
      emit("change");
    }
    function setOn(c, on) {
      const value = on === undefined ? !s.cols[c].on : !!on;
      if (s.cols[c].on === value) return;
      s.cols[c].on = value;
      log("activator", { col: c, on: value });
      emit("change");
    }
    function setPage(p) {
      if (p < 0 || p >= pages.length || p === s.page) return;
      s.page = p;
      log("page", { page: p });
      emit("change");
    }

    function snapshot() {
      const b = bar();
      tape.beats.push({
        bar: b,
        beat: beat(),
        pb: phraseBar(b),
        aud: s.cols.map((_, c) => audible(c)),
        cue: s.cols.map((col, c) => !!col.clip && col.cue && hasContent(c, col.clip.row)),
        row: s.cols.map((col) => (col.clip ? col.clip.row : -1)),
        song: s.cols.map((col, c) => (col.clip ? songAt(col.clip.page, c) : null)),
      });
    }

    // One sixteenth note. Queued launches and stops take effect on the bar line.
    function tick() {
      if (!s.playing) return null;
      s.step += 1;
      const stepInBar = s.step % STEPS_PER_BAR;
      const b = bar();
      const info = {
        step: s.step,
        bar: b,
        stepInBar: stepInBar,
        barStart: stepInBar === 0,
        beatStart: stepInBar % STEPS_PER_BEAT === 0,
        landed: [],
        stopped: [],
      };
      if (info.barStart) {
        // Judged against the phrase that was playing before this bar line changed anything.
        const pb = anchor() === null ? 1 : phraseBar(b);
        s.cols.forEach((col, c) => {
          const q = col.queued;
          if (!q) return;
          col.queued = null;
          if (q === "stop") {
            if (!col.clip) return;
            const was = col.clip;
            col.clip = null;
            info.stopped.push(c);
            log("stop", { col: c, row: was.row, page: was.page, song: songAt(was.page, c), pb: pb });
            return;
          }
          const from = col.clip ? col.clip.row : -1;
          col.clip = { page: q.page, row: q.row, startBar: b };
          info.landed.push(c);
          log("land", { col: c, row: q.row, page: q.page, song: songAt(q.page, c), pb: pb, from: from });
        });
      }
      if (info.beatStart) snapshot();
      emit("tick", info);
      return info;
    }

    function reset(setup) {
      const cfg = setup || {};
      if (cfg.layout) pages = cfg.layout.pages;
      s.step = -1;
      s.playing = false;
      s.page = cfg.page || 0;
      s.crossfader = cfg.crossfader === undefined ? 0.5 : cfg.crossfader;
      s.cols.forEach((col, c) => {
        col.clip = null;
        col.queued = null;
        col.cue = false;
        col.on = true;
        col.fader = cfg.faders ? cfg.faders[c] : 0.8;
      });
      (cfg.playing || []).forEach((p) => {
        s.cols[p.col].clip = { page: p.page || 0, row: p.row, startBar: p.startBar || 0 };
      });
      tape.events.length = 0;
      tape.beats.length = 0;
      emit("reset");
      emit("change");
    }

    return {
      state: s,
      tape: tape,
      on: function (fn) {
        subs.push(fn);
        return function () {
          const i = subs.indexOf(fn);
          if (i >= 0) subs.splice(i, 1);
        };
      },
      bar: bar,
      beat: beat,
      phraseBar: function () {
        return phraseBar(bar());
      },
      pages: function () {
        return pages;
      },
      songAt: songAt,
      hasPad: hasPad,
      audible: audible,
      level: level,
      sideGain: sideGain,
      barInLoop: barInLoop,
      press: press,
      scene: scene,
      stop: stop,
      stopAll: stopAll,
      setFader: setFader,
      setCrossfader: setCrossfader,
      setCue: setCue,
      setOn: setOn,
      setPage: setPage,
      startTransport: startTransport,
      togglePlay: togglePlay,
      tick: tick,
      reset: reset,
    };
  }

  // ── Reading the tape ──────────────────────────────────────────────────────

  // One record per finished bar. A stem counts as heard in a bar when it was
  // heard for at least half of it, so a one-beat overlap during a cut is not a clash.
  function tapeBars(tape) {
    const out = [];
    let current = null;
    tape.beats.forEach((b) => {
      if (!current || current.bar !== b.bar) {
        current = { bar: b.bar, pb: b.pb, n: 0, audN: COLS.map(() => 0), cueN: COLS.map(() => 0), row: b.row, song: b.song };
        out.push(current);
      }
      current.n += 1;
      b.aud.forEach((on, c) => {
        if (on) current.audN[c] += 1;
      });
      b.cue.forEach((on, c) => {
        if (on) current.cueN[c] += 1;
      });
    });
    return out
      .filter((r) => r.n === BEATS_PER_BAR)
      .map((r) => ({
        bar: r.bar,
        pb: r.pb,
        aud: r.audN.map((n) => n >= 2),
        cue: r.cueN.map((n) => n >= 2),
        row: r.row,
        song: r.song,
      }));
  }
  function lands(tape, pred) {
    return tape.events.filter((e) => e.type === "land" && (!pred || pred(e)));
  }
  function countBars(bars, pred) {
    return bars.reduce((n, b) => n + (pred(b) ? 1 : 0), 0);
  }
  function longestRun(bars, pred) {
    let best = 0;
    let run = 0;
    bars.forEach((b) => {
      run = pred(b) ? run + 1 : 0;
      if (run > best) best = run;
    });
    return best;
  }
  // The current unbroken run at the end of the list.
  function tailRun(bars, pred) {
    let run = 0;
    for (let i = bars.length - 1; i >= 0 && pred(bars[i]); i--) run += 1;
    return run;
  }
  // Runs of consecutive beats for which pred holds: [{start, len, open}] with positions into tape.beats.
  function beatRuns(tape, pred) {
    const runs = [];
    let start = -1;
    tape.beats.forEach((b, i) => {
      if (pred(b)) {
        if (start < 0) start = i;
      } else if (start >= 0) {
        runs.push({ start: start, len: i - start, open: false });
        start = -1;
      }
    });
    if (start >= 0) runs.push({ start: start, len: tape.beats.length - start, open: true });
    return runs;
  }
  // Where a beat sits in its 32-beat phrase: 0 is the downbeat of bar 1.
  function phrasePhase(b) {
    return b.pb === 0 ? -1 : (b.pb - 1) * BEATS_PER_BAR + b.beat;
  }
  // Within one beat of a phrase start, either side.
  function nearPhraseStart(b) {
    const phase = phrasePhase(b);
    return phase === 0 || phase === 1 || phase === BEATS_PER_PHRASE - 1;
  }

  return {
    ROLES: ROLES,
    SIDES: SIDES,
    COLS: COLS,
    ROWS: ROWS,
    CONTENT: CONTENT,
    STEPS_PER_BEAT: STEPS_PER_BEAT,
    BEATS_PER_BAR: BEATS_PER_BAR,
    STEPS_PER_BAR: STEPS_PER_BAR,
    BARS_PER_PHRASE: BARS_PER_PHRASE,
    BEATS_PER_PHRASE: BEATS_PER_PHRASE,
    AUDIBLE: AUDIBLE,
    colSide: colSide,
    colRole: colRole,
    hasContent: hasContent,
    createEngine: createEngine,
    tapeBars: tapeBars,
    lands: lands,
    countBars: countBars,
    longestRun: longestRun,
    tailRun: tailRun,
    beatRuns: beatRuns,
    phrasePhase: phrasePhase,
    nearPhraseStart: nearPhraseStart,
  };
});
