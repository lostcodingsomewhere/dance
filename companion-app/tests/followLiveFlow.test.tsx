import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { store } from "../src/store";
import {
  LIVE_TRACK_OF,
  PADS_PER_PAGE,
  renderApp,
  songOn,
  type BoothBackend,
  type Cell,
} from "./boothHarness";
import { BoothMidSet, CLUB_MIX, ORIGINAL, RECOMMENDED, press } from "./failuresFlowBooth";
import {
  NIGHT_DRIVE,
  CLUB_MIX as CLUB_MIX_IN_THE_LOG,
  SessionLog,
  backendTime,
  boothWith,
  clips,
  liveNowPlays,
  liveStops,
  playsLogged,
} from "./session-logBackend";

const THIRD_SONG = { track_id: 11, title: "Low Tide" };
const FULL_A = { crossfader: -1 };
const FULL_B = { crossfader: 1 };

function deckAPlays(scene: number): Record<string, number> {
  return Object.fromEntries(
    ["drums_a", "bass_a", "vocals_a", "other_a"].map((kind) => [LIVE_TRACK_OF[kind], scene]),
  );
}

function pageShown(): string | null {
  const pages = screen.getByRole("navigation", { name: "Pages" });
  const shown = within(pages)
    .getAllByRole("button")
    .find((page) => page.getAttribute("aria-pressed") === "true");
  return shown?.textContent ?? null;
}

describe("the Booth while the APC40 plays a prepared set", () => {
  let booth: BoothMidSet;

  afterEach(async () => {
    await booth.close();
  });

  it("turns to the page whose pads were pressed, and keeps a page you turned to until the next press", async () => {
    booth = new BoothMidSet();
    booth.inLive = [
      ...songOn(0, "a", ORIGINAL),
      ...songOn(0, "b", CLUB_MIX),
      ...songOn(1, "a", RECOMMENDED),
      ...songOn(2, "a", THIRD_SONG),
    ];
    store.setBoothPage(2);
    await booth.open();
    expect(pageShown()).toBe("3");

    booth.liveNowPlays(deckAPlays(0));
    await waitFor(() => expect(pageShown()).toBe("1"));

    fireEvent.click(screen.getByRole("button", { name: /^Page 3/ }));
    booth.liveNowPlays(deckAPlays(0));
    expect(pageShown()).toBe("3");

    booth.liveNowPlays(deckAPlays(PADS_PER_PAGE + 1));
    await waitFor(() => expect(pageShown()).toBe("2"));
  });

  it("aims a deck's ▶ at the row that started on it, not at a row armed before", async () => {
    booth = new BoothMidSet();
    booth.inLive = [...songOn(0, "a", ORIGINAL), ...songOn(1, "a", RECOMMENDED)];
    store.armDeck("a", PADS_PER_PAGE);
    await booth.open();

    booth.liveNowPlays(deckAPlays(2));
    await waitFor(() => expect(playDeckA()).toHaveAttribute("title", "Play Deck A (fire scene 3)"));
    press("Play Deck A");

    await waitFor(() =>
      expect(booth.sent("POST", "/ableton/transport/fire-deck/a/2")).toHaveLength(1),
    );
    expect(booth.sent("POST", `/ableton/transport/fire-deck/a/${PADS_PER_PAGE}`)).toEqual([]);
  });

  it("forgets a row armed in another set once the set open in Live has no such row", async () => {
    booth = new BoothMidSet();
    booth.inLive = songOn(0, "a", ORIGINAL);
    store.armDeck("a", 35);
    await booth.open();

    await waitFor(() => expect(playDeckA()).toHaveAttribute("title", "Play Deck A (fire scene 1)"));
    press("Play Deck A");

    await waitFor(() =>
      expect(booth.sent("POST", "/ableton/transport/fire-deck/a/0")).toHaveLength(1),
    );
    expect(booth.sent("POST", "/ableton/transport/fire-deck/a/35")).toEqual([]);
  });
});

function playDeckA(): HTMLElement {
  return screen.getByRole("button", { name: "Play Deck A" });
}

function keyShown(): string | null {
  return within(screen.getByRole("banner")).getByText("Key").nextElementSibling?.textContent ?? null;
}

const STEMS_OF = {
  a: ["drums_a", "bass_a", "vocals_a", "other_a"],
  b: ["drums_b", "bass_b", "vocals_b", "other_b"],
};

function fadersDown(kinds: string[]): { track_volumes: Record<string, number> } {
  return { track_volumes: Object.fromEntries(kinds.map((kind) => [`${LIVE_TRACK_OF[kind]}`, 0])) };
}

function tracksOff(kinds: string[]): { muted_kinds: string[] } {
  return { muted_kinds: kinds };
}

// The Booth tests at the top opened the app's one socket, and liveStops() only reaches sockets
// opened after boothWith(). Without the first line the next test starts with this one's decks playing.
async function liveGoesQuiet(backend: BoothBackend): Promise<void> {
  await liveNowPlays(backend, {});
  await liveStops();
  backend.restore();
}

describe("a song cued behind the crossfader", () => {
  let backend: BoothBackend;
  let log: SessionLog;

  afterEach(() => liveGoesQuiet(backend));

  it("is not logged or read as the key until the crossfader lets it through", async () => {
    log = new SessionLog();
    log.open(backendTime());
    const clubMixInAnotherKey = () => [
      ...songOn(0, "a", NIGHT_DRIVE),
      ...songOn(0, "b", CLUB_MIX_IN_THE_LOG).map((cell) => ({ ...cell, key_camelot: "6A" })),
    ];
    backend = boothWith(log, clubMixInAnotherKey);
    renderApp();
    await screen.findByRole("button", { name: /^Page 1/ });

    await liveNowPlays(backend, clips("a", 0), FULL_A);
    await waitFor(() => expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id]));

    await liveNowPlays(backend, { ...clips("a", 0), ...clips("b", 0) }, FULL_A);
    await new Promise((settled) => setTimeout(settled, 50));
    expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id]);
    expect(keyShown()).toBe("8A");

    await liveNowPlays(backend, { ...clips("a", 0), ...clips("b", 0) }, FULL_B);
    await waitFor(() =>
      expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id, CLUB_MIX_IN_THE_LOG.track_id]),
    );
    expect(keyShown()).toBe("6A");
  });
});

describe("a song started where it cannot be heard", () => {
  let backend: BoothBackend;

  afterEach(() => liveGoesQuiet(backend));

  it.each([
    ["its faders are at the bottom", fadersDown],
    ["its tracks are switched off", tracksOff],
  ])("is not logged or read as the key while %s", async (_how, silenced) => {
    const log = new SessionLog();
    log.open(backendTime());
    backend = boothWith(log, () => [
      ...songOn(0, "a", NIGHT_DRIVE),
      ...songOn(0, "b", CLUB_MIX_IN_THE_LOG).map((cell) => ({ ...cell, key_camelot: "6A" })),
    ]);
    renderApp();
    await screen.findByRole("button", { name: /^Page 1/ });
    const bothDecks = { ...clips("a", 0), ...clips("b", 0) };

    await liveNowPlays(backend, clips("a", 0));
    await waitFor(() => expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id]));

    await liveNowPlays(backend, bothDecks, silenced(STEMS_OF.b));
    await new Promise((settled) => setTimeout(settled, 50));
    expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id]);
    expect(keyShown()).toBe("8A");

    await liveNowPlays(backend, bothDecks, silenced(STEMS_OF.a));
    await waitFor(() =>
      expect(playsLogged(backend)).toEqual([NIGHT_DRIVE.track_id, CLUB_MIX_IN_THE_LOG.track_id]),
    );
    expect(keyShown()).toBe("6A");
  });
});

describe("the recs while two songs are mixed on the APC40", () => {
  const STEM_ID: Record<string, number> = {
    drums_a: 11, bass_a: 12, vocals_a: 13, other_a: 14,
    drums_b: 21, bass_b: 22, vocals_b: 23, other_b: 24,
  };
  const DECK_A_STEMS = [11, 12, 13, 14];
  let backend: BoothBackend;

  afterEach(() => liveGoesQuiet(backend));

  function withStemFiles(cells: Cell[]): Cell[] {
    return cells.map((cell) => ({ ...cell, stem_file_id: STEM_ID[cell.kind] ?? null }));
  }

  function stemsTheDrumRecsAreScoredAgainst(): number[] | undefined {
    const asked = backend
      .sent("POST", "/api/v1/recommend/by-column")
      .filter((request) => (request.body as { column: string }).column === "drums");
    const stems = (asked.at(-1)?.body as { combo_stem_ids: number[] } | undefined)?.combo_stem_ids;
    return stems?.slice().sort((a, b) => a - b);
  }

  it("are scored against the stems that are heard, not every clip in a playing row", async () => {
    const log = new SessionLog();
    log.open(backendTime());
    backend = boothWith(log, () =>
      withStemFiles([...songOn(0, "a", NIGHT_DRIVE), ...songOn(0, "b", CLUB_MIX_IN_THE_LOG)]),
    );
    renderApp();
    await screen.findByRole("button", { name: /^Page 1/ });
    const bothDecks = { ...clips("a", 0), ...clips("b", 0) };

    // Deck B's pads share deck A's rows but were never pressed.
    await liveNowPlays(backend, clips("a", 0));
    await waitFor(() => expect(stemsTheDrumRecsAreScoredAgainst()).toEqual(DECK_A_STEMS));

    // Deck B starts with its bass fader at the bottom.
    await liveNowPlays(backend, bothDecks, fadersDown(["bass_b"]));
    await waitFor(() =>
      expect(stemsTheDrumRecsAreScoredAgainst()).toEqual([...DECK_A_STEMS, 21, 23, 24]),
    );

    // The bass swap, on the faders alone.
    await liveNowPlays(backend, bothDecks, fadersDown(["bass_a"]));
    await waitFor(() =>
      expect(stemsTheDrumRecsAreScoredAgainst()).toEqual([11, 13, 14, 21, 22, 23, 24]),
    );

    // Deck A's vocal is taken out with its Track Activator.
    await liveNowPlays(backend, bothDecks, { ...fadersDown(["bass_a"]), ...tracksOff(["vocals_a"]) });
    await waitFor(() =>
      expect(stemsTheDrumRecsAreScoredAgainst()).toEqual([11, 14, 21, 22, 23, 24]),
    );
  });
});
