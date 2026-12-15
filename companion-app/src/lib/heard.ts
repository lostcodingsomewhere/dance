import type { AbletonState } from "../types";
import { sideOf } from "./roles";

// A hardware crossfader pushed to the end may stop just short of ±1.
const FULLY_ACROSS = 0.95;
// A hardware fader pulled to the bottom may stop just short of 0.
const FADER_DOWN = 0.05;

/** What stands between a playing clip and the speakers. */
export type Unheard = "off" | "fader" | "crossfader";

type WhatLiveLetsThrough = Partial<
  Pick<AbletonState, "crossfader" | "track_volumes" | "muted_kinds">
>;

function isBehindTheCrossfader(deckKind: string, crossfader: number | null | undefined): boolean {
  const side = sideOf(deckKind);
  if (side == null || crossfader == null) return false;
  return side === "a" ? crossfader >= FULLY_ACROSS : crossfader <= -FULLY_ACROSS;
}

/**
 * Why a clip playing in a deck column is not heard: the column's track is
 * switched off, its fader is at the bottom, or its deck is fully behind the
 * crossfader. Null when nothing is in the way.
 *
 * Anything Live has not reported is taken as letting the sound through, so a
 * backend that says nothing about faders changes nothing.
 */
export function whyUnheard(
  deckKind: string,
  liveTrack: number | null | undefined,
  live: WhatLiveLetsThrough,
): Unheard | null {
  if (live.muted_kinds?.includes(deckKind)) return "off";
  const fader = liveTrack == null ? undefined : live.track_volumes?.[liveTrack];
  if (fader != null && fader <= FADER_DOWN) return "fader";
  if (isBehindTheCrossfader(deckKind, live.crossfader)) return "crossfader";
  return null;
}

export function isHeard(
  deckKind: string,
  liveTrack: number | null | undefined,
  live: WhatLiveLetsThrough,
): boolean {
  return whyUnheard(deckKind, liveTrack, live) == null;
}
