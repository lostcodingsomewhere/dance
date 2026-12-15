import { describe, expect, it } from "vitest";

import { isHeard, whyUnheard } from "../src/lib/heard";

const BASS_A_TRACK = 1;
const NOTHING_IN_THE_WAY = { crossfader: 0, track_volumes: { "1": 0.85 }, muted_kinds: [] };

describe("whether a clip playing in a deck column is heard", () => {
  it("is heard when the track is on, the fader is up and the crossfader lets its deck through", () => {
    expect(whyUnheard("bass_a", BASS_A_TRACK, NOTHING_IN_THE_WAY)).toBeNull();
    expect(isHeard("bass_a", BASS_A_TRACK, NOTHING_IN_THE_WAY)).toBe(true);
  });

  it("is not heard when its track is switched off", () => {
    const live = { ...NOTHING_IN_THE_WAY, muted_kinds: ["bass_a"] };
    expect(whyUnheard("bass_a", BASS_A_TRACK, live)).toBe("off");
    expect(whyUnheard("bass_b", 5, live)).toBeNull();
  });

  it("is not heard when its fader is at the bottom, or a hair above it", () => {
    for (const bottom of [0, 0.02, 0.05]) {
      const live = { ...NOTHING_IN_THE_WAY, track_volumes: { "1": bottom } };
      expect(whyUnheard("bass_a", BASS_A_TRACK, live)).toBe("fader");
    }
  });

  it("is heard as soon as the fader is clearly off the bottom, however quiet", () => {
    for (const up of [0.06, 0.2, 1]) {
      const live = { ...NOTHING_IN_THE_WAY, track_volumes: { "1": up } };
      expect(isHeard("bass_a", BASS_A_TRACK, live)).toBe(true);
    }
  });

  it("is not heard when its deck is fully behind the crossfader", () => {
    expect(whyUnheard("bass_a", BASS_A_TRACK, { ...NOTHING_IN_THE_WAY, crossfader: 1 })).toBe(
      "crossfader",
    );
    expect(whyUnheard("bass_a", BASS_A_TRACK, { ...NOTHING_IN_THE_WAY, crossfader: 0.96 })).toBe(
      "crossfader",
    );
    expect(isHeard("bass_a", BASS_A_TRACK, { ...NOTHING_IN_THE_WAY, crossfader: 0.9 })).toBe(true);
    expect(isHeard("bass_a", BASS_A_TRACK, { ...NOTHING_IN_THE_WAY, crossfader: -1 })).toBe(true);
    expect(whyUnheard("bass_b", 5, { ...NOTHING_IN_THE_WAY, crossfader: -1 })).toBe("crossfader");
  });

  it("names the track being off before the fader, and the fader before the crossfader", () => {
    const everythingInTheWay = { crossfader: 1, track_volumes: { "1": 0 }, muted_kinds: ["bass_a"] };
    expect(whyUnheard("bass_a", BASS_A_TRACK, everythingInTheWay)).toBe("off");
    expect(whyUnheard("bass_a", BASS_A_TRACK, { ...everythingInTheWay, muted_kinds: [] })).toBe(
      "fader",
    );
  });

  it("takes whatever Live has not reported as letting the sound through", () => {
    expect(isHeard("bass_a", BASS_A_TRACK, {})).toBe(true);
    expect(isHeard("bass_a", BASS_A_TRACK, { crossfader: null, track_volumes: {} })).toBe(true);
    expect(isHeard("bass_a", undefined, { track_volumes: { "1": 0 } })).toBe(true);
  });
});
