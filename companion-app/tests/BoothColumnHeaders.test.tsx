import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { BoothColumnHeaders } from "../src/components/BoothColumnHeaders";

/**
 * The APC40 mk2's eight channel strips address Live's FIRST EIGHT TRACKS.
 * The header used to print `i + 1` — the on-screen column order — which
 * asserts a hardware mapping the app cannot guarantee: deck columns are
 * appended wherever Live's track count happens to be, so anything preceding
 * them (the user's own tracks, a different Set) makes the badge confidently
 * name a strip that controls something else.
 */

const state = {
  columns: {} as Record<string, number>,
  live: {} as Record<string, unknown>,
};

vi.mock("../src/hooks/useDeckMap", () => ({
  useDeckMap: () => ({ data: { columns: state.columns, cells: [] } }),
}));
vi.mock("../src/hooks/useAbletonState", () => ({
  useAbletonState: () => ({ soloed_kinds: [], playing_clips: {}, ...state.live }),
}));
vi.mock("../src/hooks/useTransport", () => ({
  useSoloTrack: () => ({ mutate: vi.fn() }),
}));

const ALIGNED = {
  drums_a: 0, bass_a: 1, vocals_a: 2, other_a: 3,
  drums_b: 4, bass_b: 5, vocals_b: 6, other_b: 7,
  mix_a: 8, mix_b: 9,
};
// Three of the user's own tracks first — the layout that used to lie.
const SHIFTED = Object.fromEntries(
  Object.entries(ALIGNED).map(([k, v]) => [k, v + 3]),
) as Record<string, number>;

function renderHeaders() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <BoothColumnHeaders />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  state.columns = { ...ALIGNED };
  state.live = {};
});

describe("APC40 fader badges", () => {
  it("numbers the strips from the real Ableton track index", () => {
    renderHeaders();
    expect(screen.getByTestId("fader-badge-drums_a").textContent).toBe("1");
    expect(screen.getByTestId("fader-badge-other_b").textContent).toBe("8");
  });

  it("shows no number when the column is out of the APC40's reach", () => {
    // Deck columns at 3..12: only the first five are within strips 1-8.
    state.columns = SHIFTED;
    renderHeaders();
    // drums_a is Ableton track 3 -> strip 4, NOT strip 1.
    expect(screen.getByTestId("fader-badge-drums_a").textContent).toBe("4");
    // other_b is track 10 — past the eight strips entirely.
    expect(screen.getByTestId("fader-badge-other_b").textContent).toBe("—");
  });

  it("never claims strip 1 for a column that is not Ableton track 0", () => {
    state.columns = SHIFTED;
    renderHeaders();
    const ones = Object.keys(ALIGNED)
      .filter((k) => !k.startsWith("mix"))
      .map((k) => screen.queryByTestId(`fader-badge-${k}`)?.textContent)
      .filter((t) => t === "1");
    expect(ones).toHaveLength(0);
  });
});

describe("a column that is not being heard", () => {
  function tagOn(deckKind: string): HTMLElement | null {
    return screen.queryByTestId(`unheard-${deckKind}`);
  }

  it("carries no tag while Live says nothing is in the way, or says nothing at all", () => {
    renderHeaders();
    for (const deckKind of Object.keys(ALIGNED)) expect(tagOn(deckKind)).not.toBeInTheDocument();
  });

  it("says in one word whether the track is off, the fader is down or the deck is behind the crossfader", () => {
    state.live = {
      muted_kinds: ["vocals_a"],
      track_volumes: { [ALIGNED.bass_a]: 0, [ALIGNED.drums_a]: 0.7 },
      crossfader: -1,
    };
    renderHeaders();

    expect(tagOn("vocals_a")).toHaveTextContent("off");
    expect(tagOn("vocals_a")).toHaveAttribute(
      "title",
      "Vocals A's track is switched off in Live (its Track Activator), so what plays here is left out of the recs, the key and the play log.",
    );
    expect(tagOn("bass_a")).toHaveTextContent("down");
    expect(tagOn("bass_a")?.title).toContain("Bass A's fader is at the bottom");
    // The word takes the name's place on the chip; the name stays for a screen reader.
    expect(tagOn("bass_a")?.parentElement).toHaveTextContent(/bass\s*a/i);
    for (const onDeckB of ["drums_b", "bass_b", "vocals_b", "other_b"]) {
      expect(tagOn(onDeckB)).toHaveTextContent("behind");
    }
    expect(tagOn("drums_b")?.title).toContain("Drums B's deck is fully behind the crossfader");
    expect(tagOn("drums_a")).not.toBeInTheDocument();
    expect(tagOn("other_a")).not.toBeInTheDocument();
  });

  it("goes by the column's own Ableton track, not its place on screen", () => {
    state.columns = SHIFTED;
    state.live = { track_volumes: { [ALIGNED.bass_a]: 0 } };
    const withAnotherTracksFaderDown = renderHeaders();
    // Track 1 is one of the user's own tracks here; bass_a sits on track 4.
    expect(tagOn("bass_a")).not.toBeInTheDocument();
    withAnotherTracksFaderDown.unmount();

    state.live = { track_volumes: { [SHIFTED.bass_a]: 0 } };
    renderHeaders();
    expect(tagOn("bass_a")).toHaveTextContent("down");
  });
});
