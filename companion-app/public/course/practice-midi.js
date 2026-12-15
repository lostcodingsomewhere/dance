/* The real APC40 mkII as the controller for the practice page (experimental).
 *
 * Note and controller numbers are from Akai's "APC40 Mk2 Communication
 * Protocol" v1.2; the pad layout (top row = notes 32 to 39) is from Live's own
 * APC40_MkII script. None of it has been tried on the device from this page.
 *
 * The page listens only. With "light the pads" ticked it also sends pad
 * colours. It never sends a setup message, so the APC40 stays in whatever mode
 * it was in; switch it off and on to be sure it is in its power-up mode.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.PracticeMidi = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const NOTE = {
    CLIP_LAST: 0x27,
    SOLO: 0x31,
    CLIP_STOP: 0x34,
    STOP_ALL: 0x51,
    SCENE_FIRST: 0x52,
    SCENE_LAST: 0x56,
    PLAY: 0x5b,
    UP: 0x5e,
    DOWN: 0x5f,
  };
  const CC = { TRACK_FADER: 0x07, CROSSFADER: 0x0f };
  // Velocities from the protocol's RGB table.
  const COLOR = {
    off: 0,
    green: 21,
    intro: 49,
    build: 13,
    drop: 5,
    break: 37,
    last: 5,
    "intro-dim": 50,
    "build-dim": 14,
    "drop-dim": 6,
    "break-dim": 38,
    "last-dim": 6,
  };

  function padNote(col, row, flipRows) {
    const fromBottom = flipRows ? row : 4 - row;
    return fromBottom * 8 + col;
  }
  function padAt(note, flipRows) {
    const fromBottom = Math.floor(note / 8);
    return { col: note % 8, row: flipRows ? fromBottom : 4 - fromBottom };
  }

  // One MIDI message in, one thing to do on the practice rig out (or null).
  function decode(bytes, options) {
    const flip = !!(options && options.flipRows);
    const kind = bytes[0] & 0xf0;
    const channel = bytes[0] & 0x0f;
    const d1 = bytes[1];
    const d2 = bytes.length > 2 ? bytes[2] : 0;
    if (kind === 0xb0) {
      if (d1 === CC.TRACK_FADER && channel < 8) return { type: "fader", col: channel, value: d2 / 127 };
      if (d1 === CC.CROSSFADER) return { type: "xf", value: d2 / 127 };
      return null;
    }
    const on = kind === 0x90 && d2 > 0;
    const off = kind === 0x80 || (kind === 0x90 && d2 === 0);
    if (!on && !off) return null;
    // Solo is a toggle in the power-up mode: on at one press, off at the next.
    if (d1 === NOTE.SOLO && channel < 8) return { type: "cue", col: channel, on: on };
    if (d1 <= NOTE.CLIP_LAST) {
      const at = padAt(d1, flip);
      return { type: on ? "press" : "release", col: at.col, row: at.row };
    }
    if (!on) return null;
    if (d1 === NOTE.CLIP_STOP && channel < 8) return { type: "stop", col: channel };
    if (d1 === NOTE.STOP_ALL) return { type: "stopAll" };
    if (d1 >= NOTE.SCENE_FIRST && d1 <= NOTE.SCENE_LAST) return { type: "scene", row: d1 - NOTE.SCENE_FIRST };
    if (d1 === NOTE.PLAY) return { type: "play" };
    if (d1 === NOTE.UP) return { type: "page", delta: -1 };
    if (d1 === NOTE.DOWN) return { type: "page", delta: 1 };
    return null;
  }

  // Messages that make the 40 pads show `pads[col][row]` (a COLOR name). Only what changed since `last`.
  function ledMessages(pads, last, options) {
    const flip = !!(options && options.flipRows);
    const out = [];
    for (let col = 0; col < 8; col++) {
      for (let row = 0; row < 5; row++) {
        const name = pads[col][row];
        if (last && last[col][row] === name) continue;
        out.push([0x90, padNote(col, row, flip), COLOR[name] === undefined ? 0 : COLOR[name]]);
      }
    }
    return out;
  }

  // Browser side: find the APC40 and hand its messages to `onAction`.
  function connect(handlers) {
    if (typeof navigator === "undefined" || !navigator.requestMIDIAccess) {
      return Promise.resolve({ ok: false, message: "This browser has no Web MIDI. Use Chrome or Edge." });
    }
    return navigator.requestMIDIAccess().then(
      function (access) {
        const isApc = (port) => /apc40/i.test(port.name || "");
        const inputs = Array.from(access.inputs.values());
        const input = inputs.find(isApc);
        if (!input) {
          const seen = inputs.map((p) => p.name).join(", ") || "no MIDI inputs at all";
          return { ok: false, message: "No APC40 found. This browser sees: " + seen + "." };
        }
        const output = Array.from(access.outputs.values()).find(isApc) || null;
        input.onmidimessage = function (event) {
          const action = decode(event.data, handlers.options());
          if (action) handlers.onAction(action);
        };
        return {
          ok: true,
          message: "Listening to " + input.name + ".",
          canLight: !!output,
          send: function (messages) {
            if (!output) return;
            messages.forEach((m) => output.send(m));
          },
          close: function () {
            input.onmidimessage = null;
          },
        };
      },
      function () {
        return { ok: false, message: "The browser did not allow MIDI for this page." };
      }
    );
  }

  return { NOTE: NOTE, CC: CC, COLOR: COLOR, padNote: padNote, decode: decode, ledMessages: ledMessages, connect: connect };
});
