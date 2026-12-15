/* The practice page: draws the rig, runs the takes, keeps score. */
(function () {
  "use strict";

  const E = window.PracticeEngine;
  const L = window.PracticeLessons;
  const M = window.PracticeMidi;
  const STORE_KEY = "dance_practice_v1";
  const ROLE_NAMES = ["Drums", "Bass", "Vocals", "Melody"];
  // The four letter rows of the keyboard are the top four pad rows.
  const KEY_ROWS = [
    ["Digit1", "Digit2", "Digit3", "Digit4", "Digit5", "Digit6", "Digit7", "Digit8"],
    ["KeyQ", "KeyW", "KeyE", "KeyR", "KeyT", "KeyY", "KeyU", "KeyI"],
    ["KeyA", "KeyS", "KeyD", "KeyF", "KeyG", "KeyH", "KeyJ", "KeyK"],
    ["KeyZ", "KeyX", "KeyC", "KeyV", "KeyB", "KeyN", "KeyM", "Comma"],
  ];
  const KEY_LABELS = ["12345678", "QWERTYUI", "ASDFGHJK", "ZXCVBNM,"];
  const SCENE_KEYS = ["Digit9", "KeyO", "KeyL", "Period"];

  const $ = function (id) {
    return document.getElementById(id);
  };
  function h(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // ── Remembered between visits ───────────────────────────────────────────────

  function loadStore() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
      return { lesson: saved.lesson || null, done: saved.done || {}, manual: saved.manual || {}, bpm: saved.bpm || 124, sound: saved.sound !== false };
    } catch (err) {
      return { lesson: null, done: {}, manual: {}, bpm: 124, sound: true };
    }
  }
  const store = loadStore();
  function save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(store));
    } catch (err) {
      /* private window: progress is simply not kept */
    }
  }

  // ── State ───────────────────────────────────────────────────────────────────

  const FIRST_LAYOUT = L.LESSONS[0].setup().layout;
  const engine = E.createEngine(FIRST_LAYOUT);
  let lessonIndex = 0;
  let lesson = L.LESSONS[0];
  let view = "lesson";
  let mode = "guided"; // "demo" | "guided" | "solo"
  let running = false;
  let verdict = null; // { ok, text } once a take is decided
  let result = null;
  let hintNow = null;
  let caption = "";
  let idleNote = "";
  let demoEnd = 0;
  let finishDemo = false;
  let queue = []; // steps the clock has scheduled but the ear has not reached yet
  let shown = null; // the step being heard now
  let dirty = true;
  let stale = true;
  let midi = null;
  let lastLeds = null;

  const ui = { heads: {}, pads: [], stops: [], cues: [], chips: [], faders: [], scenes: [], pages: [], clockBars: [], clockBeats: [] };

  function onStep(info, time) {
    queue.push({ time: time, bar: info.bar, stepInBar: info.stepInBar, pb: engine.phraseBar() });
    if (!info.beatStart) return;
    stale = true;
    if (running && mode === "demo") {
      L.applyDue(engine, lesson.demo, info.bar, Math.floor(info.stepInBar / E.STEPS_PER_BEAT), onDemoAction);
      if (info.barStart && info.bar > demoEnd) finishDemo = true;
    }
  }
  const audio = window.PracticeAudio.createAudio(engine, { onStep: onStep });
  audio.setBpm(store.bpm);
  audio.setSound(store.sound);

  engine.on(function (type) {
    if (type === "change" || type === "reset" || type === "event") {
      dirty = true;
      stale = true;
    }
  });

  function setupOf(which) {
    return which.setup ? which.setup() : { layout: FIRST_LAYOUT };
  }

  // ── Takes ───────────────────────────────────────────────────────────────────

  function startTake(newMode) {
    if (lesson.manual) return;
    if (!audio.start()) {
      idleNote = "This browser has no Web Audio, so the practice rig cannot run here.";
      dirty = true;
      return;
    }
    mode = newMode;
    running = true;
    verdict = null;
    caption = "";
    idleNote = "";
    finishDemo = false;
    queue = [];
    shown = null;
    demoEnd = L.scriptLength(lesson.demo) + 3;
    engine.reset(setupOf(lesson));
    engine.startTransport();
  }
  function stopTake(note) {
    running = false;
    verdict = null;
    caption = "";
    idleNote = note || "";
    finishDemo = false;
    queue = [];
    shown = null;
    engine.reset(setupOf(lesson));
  }

  function targetOf(run) {
    switch (run[0]) {
      case "press":
        return "pad-" + run[1] + "-" + run[2];
      case "scene":
        return "scene-" + run[1];
      case "stop":
        return "stop-" + run[1];
      case "setFader":
        return "fader-" + run[1];
      case "setCrossfader":
        return "xf";
      case "setCue":
        return "cue-" + run[1];
      case "setPage":
        return "page-" + run[1];
      case "pauseResume":
        return "play";
      default:
        return null;
    }
  }
  function flash(id) {
    const node = id && $(id);
    if (!node) return;
    node.classList.add("flash");
    setTimeout(function () {
      node.classList.remove("flash");
    }, 450);
  }
  function onDemoAction(action) {
    if (action.say) caption = action.say;
    flash(targetOf(action.run));
    if (action.run[0] === "pauseResume") {
      engine.togglePlay();
      setTimeout(function () {
        if (running && mode === "demo" && !engine.state.playing) engine.togglePlay();
      }, 1500);
    }
    dirty = true;
  }

  // Every hands-on move comes through here, whether from the mouse, the keyboard or the APC40.
  function act(fn) {
    if (lesson.manual || view !== "lesson") return;
    if (running && mode === "demo") return;
    if (!running) startTake(mode === "demo" ? "guided" : mode);
    if (running) fn();
  }
  function doPress(c, r) {
    act(function () {
      engine.press(c, r);
    });
  }
  function doStop(c) {
    act(function () {
      engine.stop(c);
    });
  }
  function doScene(r) {
    act(function () {
      engine.scene(r);
    });
  }
  function doStopAll() {
    act(function () {
      engine.stopAll();
    });
  }
  function doCue(c, on) {
    act(function () {
      engine.setCue(c, on);
    });
  }
  // Faders, the crossfader and the page never start a take by themselves.
  function hands() {
    return !lesson.manual && view === "lesson" && !(running && mode === "demo");
  }
  function doFader(c, value) {
    if (hands()) engine.setFader(c, value);
  }
  function doXf(value) {
    if (hands()) engine.setCrossfader(value);
  }
  function doPage(p) {
    if (hands()) engine.setPage(p);
  }
  function doPlay() {
    if (lesson.manual || view !== "lesson" || (running && mode === "demo")) return;
    if (!running) startTake(mode === "demo" ? "guided" : mode);
    else engine.togglePlay();
  }

  // ── Scoring ─────────────────────────────────────────────────────────────────

  function doneFor(id) {
    return store.done[id] || {};
  }
  function markDone(kind, value) {
    const entry = store.done[lesson.id] || {};
    entry[kind] = value === undefined ? true : value;
    store.done[lesson.id] = entry;
    save();
    renderList();
  }
  function evaluateNow() {
    if (lesson.manual) {
      result = null;
      hintNow = null;
      return;
    }
    result = L.evaluate(lesson, engine);
    if (running && mode !== "demo" && !verdict) {
      if (result.failed) verdict = { ok: false, text: result.failed };
      else if (result.passed) {
        verdict = { ok: true };
        markDone(mode);
      }
    }
    hintNow = running && mode === "guided" && !verdict ? L.hint(lesson, engine, result) : null;
  }

  // ── Building the page ───────────────────────────────────────────────────────

  function makeSlider(node, vertical, set) {
    const read = function (event) {
      const box = node.getBoundingClientRect();
      let v = vertical ? 1 - (event.clientY - box.top) / box.height : (event.clientX - box.left) / box.width;
      // The ends are easy to hit: the last few percent count as all the way.
      if (v < 0.06) v = 0;
      if (v > 0.94) v = 1;
      return Math.max(0, Math.min(1, v));
    };
    node.addEventListener("pointerdown", function (event) {
      if (event.button > 0) return;
      event.preventDefault();
      node.setPointerCapture(event.pointerId);
      set(read(event));
    });
    node.addEventListener("pointermove", function (event) {
      if (node.hasPointerCapture(event.pointerId)) set(read(event));
    });
    node.addEventListener("keydown", function (event) {
      const now = parseFloat(node.style.getPropertyValue("--v")) || 0;
      const more = vertical ? "ArrowUp" : "ArrowRight";
      const less = vertical ? "ArrowDown" : "ArrowLeft";
      let next = null;
      if (event.key === more) next = now + 0.1;
      if (event.key === less) next = now - 0.1;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = 1;
      if (next === null) return;
      event.preventDefault();
      event.stopPropagation();
      set(Math.max(0, Math.min(1, next)));
    });
  }

  function buildRig() {
    const grid = $("rig-grid");
    const put = function (node, col, row, span) {
      node.style.gridColumn = span ? col + " / span " + span : String(col);
      node.style.gridRow = String(row);
      grid.appendChild(node);
      return node;
    };
    const track = function (c) {
      return c < 4 ? c + 2 : c + 3;
    };
    const button = function (cls, id, text, act, data, label) {
      const b = h("button", cls, text);
      b.type = "button";
      b.id = id;
      b.dataset.act = act;
      Object.keys(data || {}).forEach(function (k) {
        b.dataset[k] = data[k];
      });
      if (label) b.setAttribute("aria-label", label);
      return b;
    };

    E.SIDES.forEach(function (side, i) {
      const head = h("div", "deck-head");
      head.appendChild(h("div", "deck-name"));
      head.appendChild(h("div", "deck-sub"));
      ui.heads[side] = head;
      put(head, i === 0 ? 2 : 7, 1, 4);
    });
    put(h("div", "side-head", "Scene"), 11, 2);
    for (let c = 0; c < 8; c++) put(h("div", "role", ROLE_NAMES[c % 4]), track(c), 2);

    for (let c = 0; c < 8; c++) ui.pads.push([]);
    for (let r = 0; r < 5; r++) {
      put(h("div", "row-label", L.ROW_NAMES[r]), 1, 3 + r);
      for (let c = 0; c < 8; c++) {
        const pad = button("pad sec-" + E.ROWS[r], "pad-" + c + "-" + r, undefined, "pad", { c: c, r: r }, L.COL_NAMES[c] + ", " + L.ROW_NAMES[r]);
        if (r < KEY_LABELS.length) pad.appendChild(h("span", "key", KEY_LABELS[r][c]));
        pad.appendChild(h("span", "prog"));
        ui.pads[c].push(pad);
        put(pad, track(c), 3 + r);
      }
      const scene = button("small-btn scene", "scene-" + r, "▶", "scene", { r: r }, "Scene Launch, " + L.ROW_NAMES[r] + " row");
      ui.scenes.push(scene);
      put(scene, 11, 3 + r);
    }

    put(h("div", "row-label", "Clip Stop"), 1, 8);
    put(h("div", "row-label", "Playing"), 1, 9);
    put(h("div", "row-label", "Cue"), 1, 10);
    put(h("div", "row-label", "Faders"), 1, 11);
    for (let c = 0; c < 8; c++) {
      ui.stops.push(put(button("small-btn stop", "stop-" + c, "■", "stop", { c: c }, "Clip Stop, " + L.COL_NAMES[c]), track(c), 8));
      ui.chips.push(put(h("div", "chip"), track(c), 9));
      ui.cues.push(put(button("small-btn cue", "cue-" + c, "Cue", "cue", { c: c }, "Cue, " + L.COL_NAMES[c]), track(c), 10));
      const fader = h("div", "fader");
      fader.id = "fader-" + c;
      fader.tabIndex = 0;
      fader.setAttribute("role", "slider");
      fader.setAttribute("aria-label", "Fader, " + L.COL_NAMES[c]);
      fader.setAttribute("aria-valuemin", "0");
      fader.setAttribute("aria-valuemax", "100");
      fader.appendChild(h("div", "fader-thumb"));
      makeSlider(fader, true, function (v) {
        doFader(c, v);
      });
      ui.faders.push(put(fader, track(c), 11));
    }
    put(button("small-btn", "stopall", "All", "stopall", {}, "Stop All Clips"), 11, 8);
    const meter = h("div", "meter");
    meter.title = "How loud the room is";
    meter.appendChild(h("div", "meter-fill"));
    ui.meter = put(meter, 11, 11);

    const handle = function (node) {
      const d = node.dataset;
      if (d.act === "pad") doPress(+d.c, +d.r);
      else if (d.act === "scene") doScene(+d.r);
      else if (d.act === "stop") doStop(+d.c);
      else if (d.act === "stopall") doStopAll();
      else if (d.act === "cue") doCue(+d.c);
    };
    grid.addEventListener("pointerdown", function (event) {
      const node = event.target.closest("[data-act]");
      if (!node || event.button > 0) return;
      event.preventDefault();
      handle(node);
    });
    // A click with no pointer behind it is the keyboard (Enter or Space on a focused button).
    grid.addEventListener("click", function (event) {
      const node = event.target.closest("[data-act]");
      if (node && event.detail === 0) handle(node);
    });

    makeSlider($("xf"), false, doXf);
    $("play").addEventListener("click", doPlay);
  }

  function buildClock() {
    const clock = $("clock");
    const live = h("div", "clock");
    live.id = "clock-live";
    live.style.margin = "0";
    const bars = h("div", "clock-bars");
    for (let i = 0; i < E.BARS_PER_PHRASE; i++) {
      const bar = h("div", "clock-bar" + (i === E.BARS_PER_PHRASE - 1 ? " last" : ""), String(i + 1));
      ui.clockBars.push(bar);
      bars.appendChild(bar);
    }
    const beats = h("div", "clock-beats");
    for (let i = 0; i < E.BEATS_PER_BAR; i++) {
      const beat = h("div", "clock-beat");
      ui.clockBeats.push(beat);
      beats.appendChild(beat);
    }
    ui.clockNote = h("div", "clock-note");
    live.appendChild(bars);
    live.appendChild(beats);
    live.appendChild(ui.clockNote);
    ui.clockLive = live;
    ui.clockOff = h("div", "clock-note", "Guides off: no clock and no hints. Count the phrase yourself.");
    clock.appendChild(live);
    clock.appendChild(ui.clockOff);
  }

  function renderList() {
    const list = $("lesson-list");
    list.textContent = "";
    L.LESSONS.forEach(function (item, i) {
      const li = h("li");
      const b = h("button", i === lessonIndex && view === "lesson" ? "current" : "");
      b.type = "button";
      b.appendChild(h("span", "num", String(i + 1)));
      b.appendChild(h("span", "name", item.title));
      const done = doneFor(item.id);
      const pips = h("span", "pips");
      const kinds = item.manual ? ["rig"] : ["guided", "solo", "rig"];
      kinds.forEach(function (kind) {
        pips.appendChild(h("span", "pip" + (done[kind] ? " on" : "")));
      });
      pips.title = item.manual ? "Done on the rig" : "Passed with guides on · with guides off · done on the rig";
      b.appendChild(pips);
      b.addEventListener("click", function () {
        show("lesson");
        showLesson(i);
      });
      li.appendChild(b);
      list.appendChild(li);
    });
  }

  function fillList(node, items) {
    node.textContent = "";
    items.forEach(function (text) {
      node.appendChild(h("li", "", text));
    });
  }

  function showLesson(i) {
    lessonIndex = i;
    lesson = L.LESSONS[i];
    store.lesson = lesson.id;
    save();
    $("lesson-eyebrow").textContent = "Lesson " + (i + 1) + " of " + L.LESSONS.length + " · about " + lesson.minutes + " minutes";
    $("lesson-title").textContent = lesson.title;
    $("lesson-goal").textContent = lesson.goal;
    $("lesson-why").textContent = lesson.why;
    $("trainer").hidden = !!lesson.manual;
    $("manual").hidden = !lesson.manual;
    if (lesson.manual) {
      fillList($("manual-steps"), lesson.steps);
      const list = $("manual-list");
      list.textContent = "";
      const ticks = store.manual[lesson.id] || {};
      lesson.checklist.forEach(function (text, n) {
        const li = h("li");
        const label = h("label");
        const box = h("input");
        box.type = "checkbox";
        box.checked = !!ticks[n];
        box.addEventListener("change", function () {
          ticks[n] = box.checked;
          store.manual[lesson.id] = ticks;
          save();
          markDone("rig", lesson.checklist.every(function (_, k) {
            return !!ticks[k];
          }));
        });
        label.appendChild(box);
        label.appendChild(h("span", "", text));
        li.appendChild(label);
        list.appendChild(li);
      });
      $("manual-pass").textContent = "Done when: " + lesson.rig.pass;
    } else {
      fillList($("steps"), lesson.steps);
      fillList($("rig-steps"), lesson.rig.steps);
      $("rig-pass").textContent = "Done when: " + lesson.rig.pass;
      $("rig-done").checked = !!doneFor(lesson.id).rig;
    }
    mode = "guided";
    stopTake();
    renderList();
    if (history.replaceState) history.replaceState(null, "", "#" + lesson.id);
  }

  function show(name) {
    if (view === "lesson" && name !== "lesson" && running) stopTake();
    view = name;
    $("view-lesson").hidden = name !== "lesson";
    $("view-map").hidden = name !== "map";
    $("view-midi").hidden = name !== "midi";
    $("open-map").classList.toggle("current", name === "map");
    $("open-midi").classList.toggle("current", name === "midi");
    if (name === "map" && history.replaceState) history.replaceState(null, "", "#map");
    if (name === "midi" && history.replaceState) history.replaceState(null, "", "#apc40");
    renderList();
    dirty = true;
  }

  // ── Drawing what is happening ───────────────────────────────────────────────

  function coach() {
    const node = $("coach");
    let text = "";
    let cls = "coach";
    if (!running) text = idleNote || "Watch it once with Show me, then try it. Pads wait for the next bar line; faders do not.";
    else if (mode === "demo") text = caption || "Watch the pads and the clock.";
    else if (verdict && verdict.ok) {
      cls += " pass";
      text = mode === "guided" ? "Passed with the guides on. Now do it with the guides off." : "Passed with the guides off. Now do it on the rig.";
    } else if (verdict) {
      cls += " fail";
      text = "This take is over. " + verdict.text + " Press Try it to go again.";
    } else if (mode === "solo") text = "Guides off. Count the phrase yourself.";
    else if (hintNow) {
      text = hintNow.text;
      if (hintNow.now) cls += " now";
    }
    node.textContent = text;
    node.className = cls;
  }

  function render() {
    if (lesson.manual) return;
    const st = engine.state;
    const page = engine.pages()[st.page];
    E.SIDES.forEach(function (side) {
      const id = page[side];
      const head = ui.heads[side];
      const song = id ? L.SONGS[id] : null;
      head.classList.toggle("empty", !song);
      head.firstChild.textContent = "Deck " + side.toUpperCase() + (song ? " · " + song.title : " · no song on this page");
      head.lastChild.textContent = song ? song.key + " (" + song.camelot + ") · " + song.note : "";
    });
    for (let c = 0; c < 8; c++) {
      const col = st.cols[c];
      const has = engine.hasPad(st.page, c);
      for (let r = 0; r < 5; r++) {
        const pad = ui.pads[c][r];
        const queued = !!col.queued && col.queued !== "stop" && col.queued.page === st.page && col.queued.row === r;
        const playing = !!col.clip && col.clip.page === st.page && col.clip.row === r;
        pad.classList.toggle("none", !has);
        pad.classList.toggle("silent", !E.hasContent(c, r));
        pad.classList.toggle("queued", queued);
        pad.classList.toggle("playing", playing && !queued);
      }
      ui.stops[c].classList.toggle("live", !!col.clip);
      ui.stops[c].classList.toggle("queued", col.queued === "stop");
      ui.cues[c].classList.toggle("on", col.cue);
      ui.cues[c].setAttribute("aria-pressed", String(col.cue));
      const chip = ui.chips[c];
      let text = "";
      let cls = "chip";
      if (col.clip) {
        text = L.ROW_NAMES[col.clip.row] + (col.clip.page !== st.page ? " · page " + (col.clip.page + 1) : "");
        if (engine.audible(c)) {
          cls += " room";
          chip.title = "Heard in the room";
        } else if (col.cue && E.hasContent(c, col.clip.row)) {
          cls += " phones";
          chip.title = "Heard in the headphones only";
        } else chip.title = "Playing, but nobody hears it";
      }
      chip.textContent = text;
      chip.className = cls;
      ui.faders[c].style.setProperty("--v", String(col.fader));
      ui.faders[c].setAttribute("aria-valuenow", String(Math.round(col.fader * 100)));
    }
    $("xf").style.setProperty("--v", String(st.crossfader));
    $("xf").setAttribute("aria-valuenow", String(Math.round(st.crossfader * 100)));
    $("play").classList.toggle("on", st.playing);
    $("play").textContent = st.playing ? "Play (on)" : "Play";

    const pages = $("pages");
    if (ui.pages.length !== engine.pages().length) {
      pages.textContent = "";
      ui.pages = [];
      pages.appendChild(h("span", "", "Page"));
      engine.pages().forEach(function (_, n) {
        const b = h("button", "small-btn page-btn", String(n + 1));
        b.type = "button";
        b.id = "page-" + n;
        b.addEventListener("click", function () {
          doPage(n);
        });
        ui.pages.push(b);
        pages.appendChild(b);
      });
    }
    ui.pages.forEach(function (b, n) {
      b.classList.toggle("current", n === st.page);
      b.classList.toggle("live", st.cols.some(function (col) {
        return col.clip && col.clip.page === n;
      }));
    });

    document.querySelectorAll(".target").forEach(function (node) {
      node.classList.remove("target", "now");
    });
    if (hintNow) {
      hintNow.targets.forEach(function (id) {
        const node = $(id);
        if (!node) return;
        node.classList.add("target");
        if (hintNow.now) node.classList.add("now");
      });
    }

    coach();
    const checks = $("checks");
    checks.textContent = "";
    (result ? result.checks : []).forEach(function (check) {
      const li = h("li", check.done ? "done" : "");
      li.appendChild(h("span", "mark", check.done ? "✓" : "○"));
      li.appendChild(h("span", "", check.label));
      if (check.detail) li.appendChild(h("span", "detail", check.detail));
      checks.appendChild(li);
    });

    $("rig").classList.toggle("demo", running && mode === "demo");
    $("btn-demo").classList.toggle("active", running && mode === "demo");
    $("btn-guided").classList.toggle("active", running && mode === "guided");
    $("btn-solo").classList.toggle("active", running && mode === "solo");
    const blind = running && mode === "solo";
    ui.clockLive.hidden = blind;
    ui.clockOff.hidden = !blind;
    renderClock();
  }

  function renderClock() {
    const pb = shown ? shown.pb : 0;
    const beat = shown ? Math.floor(shown.stepInBar / E.STEPS_PER_BEAT) : -1;
    ui.clockBars.forEach(function (node, i) {
      node.classList.toggle("on", pb === i + 1);
    });
    ui.clockBeats.forEach(function (node, i) {
      node.classList.toggle("on", beat === i);
    });
    let note = "";
    if (shown && pb === 0) note = "Nothing is playing yet.";
    else if (pb === E.BARS_PER_PHRASE) note = "Bar 8: what you press now starts on bar 1.";
    else if (pb > 0) note = "Bar " + pb + " of 8";
    ui.clockNote.textContent = note;
  }

  function sendLeds() {
    if (!midi || !midi.canLight) return;
    if (!$("midi-light").checked) return;
    const st = engine.state;
    const blinkOn = shown ? Math.floor(shown.stepInBar / 2) % 2 === 0 : true;
    const frame = [];
    for (let c = 0; c < 8; c++) {
      const col = st.cols[c];
      const has = !lesson.manual && engine.hasPad(st.page, c);
      frame.push([]);
      for (let r = 0; r < 5; r++) {
        const queued = !!col.queued && col.queued !== "stop" && col.queued.page === st.page && col.queued.row === r;
        const playing = !!col.clip && col.clip.page === st.page && col.clip.row === r;
        let name = "off";
        if (has && queued) name = blinkOn ? "green" : "off";
        else if (has && playing) name = "green";
        else if (has) name = E.ROWS[r] + (E.hasContent(c, r) ? "" : "-dim");
        frame[c].push(name);
      }
    }
    midi.send(M.ledMessages(frame, lastLeds, { flipRows: $("midi-flip").checked }));
    lastLeds = frame;
  }

  // The clock runs a little ahead of the ear; show each step when it is heard.
  function syncClock() {
    const now = audio.now();
    let moved = false;
    while (queue.length && queue[0].time <= now) {
      shown = queue.shift();
      moved = true;
    }
    if (!moved) return;
    renderClock();
    const st = engine.state;
    for (let c = 0; c < 8; c++) {
      const clip = st.cols[c].clip;
      if (!clip || clip.page !== st.page) continue;
      const p = (engine.barInLoop(c, shown.bar) * E.STEPS_PER_BAR + shown.stepInBar + 1) / (E.BARS_PER_PHRASE * E.STEPS_PER_BAR);
      ui.pads[c][clip.row].style.setProperty("--p", p.toFixed(3));
    }
    sendLeds();
  }

  function frame() {
    if (finishDemo) {
      finishDemo = false;
      mode = "guided";
      stopTake("Your turn. Press Try it, guides on.");
    }
    syncClock();
    if (stale) {
      stale = false;
      evaluateNow();
      dirty = true;
    }
    if (dirty) {
      dirty = false;
      render();
    }
    if (ui.meter) ui.meter.firstChild.style.setProperty("--v", String(Math.min(1, audio.level() * 3.2)));
  }
  function loop() {
    frame();
    requestAnimationFrame(loop);
  }

  // ── Wiring ──────────────────────────────────────────────────────────────────

  function describe(action) {
    if (action.type === "press" || action.type === "release") return action.type + ": column " + (action.col + 1) + ", row " + (action.row + 1) + (action.row === 0 ? " (top)" : action.row === 4 ? " (bottom)" : "");
    if (action.type === "stop" || action.type === "cue") return action.type + ": column " + (action.col + 1);
    if (action.type === "scene") return "scene launch: row " + (action.row + 1);
    if (action.type === "fader") return "fader " + (action.col + 1) + ": " + Math.round(action.value * 100) + "%";
    if (action.type === "xf") return "crossfader: " + Math.round(action.value * 100) + "%";
    return action.type;
  }
  function onMidi(action) {
    $("midi-last").textContent = "Last thing the APC40 sent: " + describe(action);
    switch (action.type) {
      case "press":
        doPress(action.col, action.row);
        break;
      case "release":
        // In its power-up mode the APC40 may switch a pad's light off on release: send it again.
        if (lastLeds) lastLeds[action.col][action.row] = null;
        break;
      case "stop":
        doStop(action.col);
        break;
      case "scene":
        doScene(action.row);
        break;
      case "stopAll":
        doStopAll();
        break;
      case "fader":
        doFader(action.col, action.value);
        break;
      case "xf":
        doXf(action.value);
        break;
      case "play":
        doPlay();
        break;
      case "cue":
        doCue(action.col, action.on);
        break;
      case "page":
        doPage(engine.state.page + action.delta);
        break;
      default:
        break;
    }
  }

  function wire() {
    $("btn-demo").addEventListener("click", function () {
      startTake("demo");
    });
    $("btn-guided").addEventListener("click", function () {
      startTake("guided");
    });
    $("btn-solo").addEventListener("click", function () {
      startTake("solo");
    });
    $("btn-stop").addEventListener("click", function () {
      stopTake();
    });
    $("tempo").value = String(store.bpm);
    $("tempo").addEventListener("change", function (event) {
      store.bpm = parseInt(event.target.value, 10);
      audio.setBpm(store.bpm);
      save();
    });
    const sound = $("btn-sound");
    const paintSound = function () {
      sound.textContent = store.sound ? "Sound on" : "Sound off";
      sound.setAttribute("aria-pressed", String(store.sound));
    };
    paintSound();
    sound.addEventListener("click", function () {
      store.sound = !store.sound;
      audio.setSound(store.sound);
      save();
      paintSound();
    });
    $("rig-done").addEventListener("change", function (event) {
      markDone("rig", event.target.checked);
    });
    $("open-map").addEventListener("click", function () {
      show("map");
    });
    $("open-midi").addEventListener("click", function () {
      show("midi");
    });

    $("midi-connect").addEventListener("click", function () {
      const status = $("midi-status");
      status.textContent = "Asking the browser…";
      M.connect({
        options: function () {
          return { flipRows: $("midi-flip").checked };
        },
        onAction: onMidi,
      }).then(function (conn) {
        status.textContent = conn.message + (conn.ok && !conn.canLight ? " No way to send to it, so the pads cannot be lit from here." : "");
        status.classList.toggle("ok", !!conn.ok);
        if (midi) midi.close();
        midi = conn.ok ? conn : null;
        lastLeds = null;
      });
    });
    $("midi-light").addEventListener("change", function (event) {
      if (!midi || !midi.canLight) return;
      if (event.target.checked) {
        lastLeds = null;
        sendLeds();
        return;
      }
      const dark = [];
      for (let c = 0; c < 8; c++) dark.push(["off", "off", "off", "off", "off"]);
      midi.send(M.ledMessages(dark, null, { flipRows: $("midi-flip").checked }));
      lastLeds = null;
    });
    $("midi-flip").addEventListener("change", function () {
      lastLeds = null;
    });

    document.addEventListener("keydown", function (event) {
      if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
      const tag = event.target && event.target.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (view !== "lesson" || lesson.manual) return;
      for (let r = 0; r < KEY_ROWS.length; r++) {
        const c = KEY_ROWS[r].indexOf(event.code);
        if (c < 0) continue;
        event.preventDefault();
        if (event.shiftKey) doStop(c);
        else doPress(c, r);
        return;
      }
      const sceneRow = SCENE_KEYS.indexOf(event.code);
      if (sceneRow >= 0) {
        event.preventDefault();
        doScene(sceneRow);
      } else if (event.code === "ArrowLeft") {
        event.preventDefault();
        doXf(0);
      } else if (event.code === "ArrowRight") {
        event.preventDefault();
        doXf(1);
      } else if (event.code === "ArrowDown") {
        event.preventDefault();
        doXf(0.5);
      } else if (event.code === "BracketLeft") doPage(engine.state.page - 1);
      else if (event.code === "BracketRight") doPage(engine.state.page + 1);
    });
  }

  function boot() {
    buildRig();
    buildClock();
    window.PracticeMap.render($("map"));
    wire();
    const wanted = (location.hash || "").replace("#", "");
    let start = L.LESSONS.findIndex(function (item) {
      return item.id === (wanted || store.lesson);
    });
    if (start < 0) start = 0;
    showLesson(start);
    if (wanted === "map") show("map");
    if (wanted === "apc40") show("midi");
    loop();
    // A hidden tab gets no animation frames; keep the take and the score moving anyway.
    setInterval(function () {
      if (document.hidden) frame();
    }, 300);
  }

  // For the console and for checking the page by script.
  window.practice = {
    engine: engine,
    audio: audio,
    start: startTake,
    stop: stopTake,
    lesson: function (i) {
      show("lesson");
      showLesson(i);
    },
    state: function () {
      return { lesson: lesson.id, mode: mode, running: running, verdict: verdict, result: result, hint: hintNow, shown: shown };
    },
  };

  boot();
})();
