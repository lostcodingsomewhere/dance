import { screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import {
  BoothBackend,
  LIVE_TRACK_OF,
  deck,
  renderApp,
  songOn,
  type SeenRequest,
} from "./boothHarness";

const ON_DECK_A = { track_id: 7, title: "Night Drive" };
const ON_DECK_B = { track_id: 8, title: "Half Light" };
const SIDES = ["A", "B"] as const;

function twoSongsLoaded({ path }: SeenRequest): unknown {
  if (path.endsWith("/ableton/decks")) {
    return {
      columns: LIVE_TRACK_OF,
      cells: [...songOn(0, "a", ON_DECK_A), ...songOn(0, "b", ON_DECK_B)],
    };
  }
  return undefined;
}

function control(side: "A" | "B", name: string): HTMLElement | null {
  return within(deck(side)).queryByRole("button", { name: `${name} Deck ${side}` });
}

let backend: BoothBackend;

afterEach(() => {
  backend.restore();
});

describe("the two decks", () => {
  it("sit side by side, each with play, stop and headphone monitoring", async () => {
    backend = new BoothBackend(twoSongsLoaded);
    renderApp();
    await screen.findByRole("region", { name: "Deck A" });

    for (const side of SIDES) {
      expect(control(side, "Play")).toBeInTheDocument();
      expect(control(side, "Stop")).toBeInTheDocument();
      expect(control(side, "PFL")).toBeInTheDocument();
    }
    const columns = Array.from(deck("A").parentElement!.children);
    expect(columns).toHaveLength(2);
    expect(columns[0]).toBe(deck("A"));
    expect(columns[1]).toBe(deck("B"));
  });
});

describe("the decks with nothing loaded", () => {
  it("say what to do next", async () => {
    backend = new BoothBackend(({ path }) =>
      path.endsWith("/ableton/decks") ? { columns: null, cells: [] } : undefined,
    );
    renderApp();

    expect(
      await screen.findByText(
        "Nothing is loaded on the decks. Load a pick with ⤒A or ⤒B below, or open a set in Live.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/recs banner/)).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Deck A" })).not.toBeInTheDocument();
  });
});
