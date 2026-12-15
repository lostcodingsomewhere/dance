// The practice page served at /course/practice.html.
//
// Plain JS on purpose: it reads files with Node, and the app's TypeScript
// build has no Node types. The page's files live in docs/course and are
// copied into public/course; the first test keeps the two the same.
import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

// Paths are built from strings: under jsdom the global URL is not Node's.
const HERE = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const DOCS = resolve(HERE, "..", "..", "docs", "course") + sep;
const PUBLIC = resolve(HERE, "..", "public", "course") + sep;

const E = require(DOCS + "practice-engine.js");
const L = require(DOCS + "practice-lessons.js");
const M = require(DOCS + "practice-midi.js");

const DA = 0, BA = 1, DB = 4, BB = 5, MB = 7;
const DROP = 2;
const graded = L.LESSONS.filter((lesson) => !lesson.manual);

function lessonById(id) {
  return L.LESSONS.find((lesson) => lesson.id === id);
}
function run(id, script, tailBars) {
  const lesson = lessonById(id);
  const engine = E.createEngine(lesson.setup().layout);
  return L.runScript(engine, lesson, script, tailBars);
}

describe("course files", () => {
  it("are the same in docs/course and in the app's public/course", () => {
    const docs = readdirSync(DOCS).sort();
    expect(readdirSync(PUBLIC).sort()).toEqual(docs);
    for (const name of docs) {
      expect(readFileSync(PUBLIC + name).equals(readFileSync(DOCS + name)), name).toBe(true);
    }
  });

  it("the practice page loads every script it needs, engine first", () => {
    const html = readFileSync(DOCS + "practice.html", "utf8");
    const scripts = [...html.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]);
    expect(scripts).toEqual([
      "practice-engine.js",
      "practice-lessons.js",
      "practice-audio.js",
      "practice-midi.js",
      "practice-map.js",
      "practice-ui.js",
    ]);
    for (const name of scripts) expect(readdirSync(DOCS)).toContain(name);
  });

  it("the course links to the practice page", () => {
    expect(readFileSync(DOCS + "index.html", "utf8")).toContain('href="practice.html"');
  });
});

describe("practice rig", () => {
  it("a pad waits for the next bar line, a fader does not", () => {
    const engine = E.createEngine(lessonById("make-sound").setup().layout);
    engine.reset({ crossfader: 0 });
    engine.startTransport();
    // The first tick plays step 0 of bar 0, so the 17th is the first step of bar 1.
    for (let i = 0; i < 5; i++) engine.tick();
    engine.press(DA, DROP);
    expect(engine.state.cols[DA].clip).toBe(null);
    for (let i = 0; i < 11; i++) engine.tick();
    expect(engine.state.cols[DA].clip).toBe(null);
    engine.tick();
    expect(engine.state.cols[DA].clip).toMatchObject({ row: DROP, startBar: 1 });
    expect(engine.audible(DA)).toBe(true);
    engine.setFader(DA, 0);
    expect(engine.audible(DA)).toBe(false);
  });

  it("Clip Stop also waits for the bar line", () => {
    const engine = E.createEngine(lessonById("make-sound").setup().layout);
    engine.reset({ crossfader: 0, playing: [{ col: DA, row: DROP }] });
    engine.startTransport();
    engine.tick();
    engine.stop(DA);
    for (let i = 0; i < 15; i++) engine.tick();
    expect(engine.state.cols[DA].clip).not.toBe(null);
    engine.tick();
    expect(engine.state.cols[DA].clip).toBe(null);
  });

  it("the crossfader hard to one side takes the other deck out of the room", () => {
    const engine = E.createEngine(lessonById("make-sound").setup().layout);
    engine.reset({ crossfader: 0, playing: [{ col: DA, row: DROP }, { col: DB, row: DROP }] });
    expect([engine.audible(DA), engine.audible(DB)]).toEqual([true, false]);
    engine.setCrossfader(1);
    expect([engine.audible(DA), engine.audible(DB)]).toEqual([false, true]);
    engine.setCrossfader(0.5);
    expect([engine.audible(DA), engine.audible(DB)]).toEqual([true, true]);
  });

  it("a scene launch starts both decks and stops a column with nothing in that row", () => {
    const layout = { pages: [{ a: "night", b: "night_remix" }, { a: "low_tide", b: null }] };
    const engine = E.createEngine(layout);
    engine.reset({ layout: layout, playing: [{ col: DB, row: DROP, page: 0 }] });
    engine.startTransport();
    engine.tick();
    engine.setPage(1);
    engine.scene(DROP);
    for (let i = 0; i < 16; i++) engine.tick();
    expect(engine.state.cols[DA].clip).toMatchObject({ page: 1, row: DROP });
    expect(engine.state.cols[DB].clip).toBe(null);
  });

  it("a stem with nothing to play in a section is never heard", () => {
    const engine = E.createEngine(lessonById("make-sound").setup().layout);
    engine.reset({ crossfader: 0, playing: [{ col: BA, row: 0 }] });
    expect(E.hasContent(BA, 0)).toBe(false);
    expect(engine.audible(BA)).toBe(false);
  });
});

describe("practice lessons", () => {
  it("there are twelve, each with what the page shows", () => {
    expect(L.LESSONS).toHaveLength(12);
    for (const lesson of L.LESSONS) {
      expect(lesson.title && lesson.goal && lesson.why, lesson.id).toBeTruthy();
      expect(lesson.steps.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.rig.pass, lesson.id).toBeTruthy();
    }
    expect(new Set(L.LESSONS.map((lesson) => lesson.id)).size).toBe(12);
  });

  it.each(graded.map((lesson) => [lesson.id]))("%s: the worked take passes", (id) => {
    const lesson = lessonById(id);
    const result = run(id, lesson.solution || lesson.demo);
    expect(result.checks.filter((check) => !check.done).map((check) => check.label)).toEqual([]);
    expect(result.failed).toBe(null);
    expect(result.passed).toBe(true);
  });

  it.each(graded.map((lesson) => [lesson.id]))("%s: Show me never demonstrates a failing move", (id) => {
    expect(run(id, lessonById(id).demo).failed).toBe(null);
  });

  it.each(graded.map((lesson) => [lesson.id]))("%s: doing nothing does not pass", (id) => {
    expect(run(id, [], 20).passed).toBe(false);
  });

  it.each(graded.map((lesson) => [lesson.id]))("%s: every hint points at controls the page has", (id) => {
    const lesson = lessonById(id);
    const engine = E.createEngine(lesson.setup().layout);
    const script = lesson.solution || lesson.demo;
    const known = /^(pad-[0-7]-[0-4]|scene-[0-4]|fader-[0-7]|stop-[0-7]|cue-[0-7]|page-[0-9]|xf|play)$/;
    engine.reset(lesson.setup());
    engine.startTransport();
    const steps = (L.scriptLength(script) + 6) * E.STEPS_PER_BAR;
    for (let i = 0; i < steps; i++) {
      const info = engine.tick();
      if (!info.beatStart) continue;
      L.applyDue(engine, script, info.bar, Math.floor(info.stepInBar / E.STEPS_PER_BEAT));
      const hint = L.hint(lesson, engine, L.evaluate(lesson, engine));
      expect(typeof hint.text).toBe("string");
      for (const target of hint.targets) expect(target).toMatch(known);
    }
  });

  it("land on the one: a change in the middle of the phrase breaks the run", () => {
    const result = run("land-on-the-one", [
      { at: [7, 1], run: ["press", DA, DROP] },
      { at: [11, 1], run: ["press", DA, 0] },
    ]);
    expect(result.passed).toBe(false);
    expect(result.checks[0].detail).toContain("the last miss started on bar 5");
  });

  it("add a deck: bringing Bass B in without stopping Bass A ends the take", () => {
    const result = run("add-a-deck", [
      { at: [7, 0], run: ["press", DB, DROP] },
      { at: [7, 1], run: ["press", BB, DROP] },
    ]);
    expect(result.failed).toBe("Two basslines were up together.");
    expect(result.passed).toBe(false);
  });

  it("add a deck: stopping Deck A's groove with nothing to replace it ends the take", () => {
    const result = run("add-a-deck", [
      { at: [7, 0], run: ["stop", DA] },
      { at: [7, 1], run: ["stop", BA] },
    ]);
    expect(result.failed).toBe("The drums or the bass dropped out for a bar.");
  });

  it("add a deck: the swap in the middle of a phrase ends the take", () => {
    const result = run("add-a-deck", [
      { at: [3, 0], run: ["press", DB, DROP] },
      { at: [3, 1], run: ["press", BB, DROP] },
      { at: [3, 2], run: ["stop", DA] },
      { at: [3, 3], run: ["stop", BA] },
    ]);
    expect(result.failed).toBe("Deck B started in the middle of the phrase.");
  });

  it("cue first: a song that reaches the speakers before it was checked ends the take", () => {
    const result = run("cue-first", [
      { at: [1, 0], run: ["setCrossfader", 0.5] },
      { at: [1, 1], run: ["press", MB, DROP] },
    ]);
    expect(result.failed).toBe("Glass reached the speakers.");
  });

  it("rescue: leaving two songs fighting for a phrase ends the take", () => {
    expect(run("rescue", [], 10).failed).toBe("Eight bars went by with two songs fighting.");
  });

  it("rescue: stopping everything is not a rescue", () => {
    expect(run("rescue", [{ at: [0, 1], run: ["stopAll"] }], 10).failed).toBe("The drums stopped.");
  });
});

describe("APC40 messages", () => {
  it("the top pad row is notes 32 to 39, as in Live's own script", () => {
    expect(M.decode([0x90, 32, 127])).toEqual({ type: "press", col: 0, row: 0 });
    expect(M.decode([0x90, 39, 127])).toEqual({ type: "press", col: 7, row: 0 });
    expect(M.decode([0x90, 0, 127])).toEqual({ type: "press", col: 0, row: 4 });
    expect(M.decode([0x90, 0, 127], { flipRows: true })).toEqual({ type: "press", col: 0, row: 0 });
    expect(M.padNote(0, 0, false)).toBe(32);
    expect(M.padNote(7, 4, false)).toBe(7);
  });

  it("a pad's release is told apart from its press", () => {
    expect(M.decode([0x80, 32, 0])).toEqual({ type: "release", col: 0, row: 0 });
    expect(M.decode([0x90, 32, 0])).toEqual({ type: "release", col: 0, row: 0 });
  });

  it("the per-track buttons carry their column in the channel", () => {
    expect(M.decode([0x93, 0x34, 127])).toEqual({ type: "stop", col: 3 });
    expect(M.decode([0x95, 0x31, 127])).toEqual({ type: "cue", col: 5, on: true });
    expect(M.decode([0x85, 0x31, 0])).toEqual({ type: "cue", col: 5, on: false });
    expect(M.decode([0x83, 0x34, 0])).toBe(null);
  });

  it("scene launch, stop all, play and the page arrows", () => {
    expect(M.decode([0x90, 0x52, 127])).toEqual({ type: "scene", row: 0 });
    expect(M.decode([0x90, 0x56, 127])).toEqual({ type: "scene", row: 4 });
    expect(M.decode([0x90, 0x51, 127])).toEqual({ type: "stopAll" });
    expect(M.decode([0x90, 0x5b, 127])).toEqual({ type: "play" });
    expect(M.decode([0x90, 0x5e, 127])).toEqual({ type: "page", delta: -1 });
    expect(M.decode([0x90, 0x5f, 127])).toEqual({ type: "page", delta: 1 });
  });

  it("faders and the crossfader", () => {
    expect(M.decode([0xb2, 0x07, 127])).toEqual({ type: "fader", col: 2, value: 1 });
    expect(M.decode([0xb0, 0x0f, 0])).toEqual({ type: "xf", value: 0 });
    expect(M.decode([0xb0, 0x30, 64])).toBe(null);
  });

  it("only the pads that changed are lit again", () => {
    const frame = () => Array.from({ length: 8 }, () => ["intro", "build", "drop", "break", "last"]);
    const first = M.ledMessages(frame(), null);
    expect(first).toHaveLength(40);
    expect(first).toContainEqual([0x90, 32, M.COLOR.intro]);
    const next = frame();
    next[3][2] = "green";
    expect(M.ledMessages(next, frame())).toEqual([[0x90, M.padNote(3, 2, false), M.COLOR.green]]);
  });
});
