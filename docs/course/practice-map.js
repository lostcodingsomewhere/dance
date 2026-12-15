/* The APC40 mkII control by control, for this rig.
 *
 * "does" is what the control does in Live (Akai's user guide, and Live's own
 * APC40_MkII script for how the pads light). "rig" is what that means in a Set
 * written by this app. Nothing here was checked on the device for this page:
 * lesson 1 on the rig is where each one gets ticked off.
 */
(function (root, factory) {
  root.PracticeMap = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const CONTROLS = {
    knobs: {
      name: "Assignable knobs, with Pan / Sends / User",
      does: "Eight knobs, one per column. The three buttons choose what they turn: each track's pan, one of its sends, or whatever you map yourself in Live's MIDI Map Mode.",
      rig: "Press Sends and each knob is how much of that stem goes to Send A, the Reverb return. Hold Sends and press Track Selector 2 and they become Send B, the Delay return. Both returns, with the effects loaded, are in every Set the app writes.",
      care: "Not tried on this rig yet. Turn a vocal's send up and listen for the reverb before you rely on it. In Pan mode the knobs move stems off-centre, so stay out of Pan.",
    },
    pads: {
      name: "Clip Launch pads (8 × 5)",
      does: "Each pad starts the clip in its slot, at the next bar line. A stopped pad shows the clip's colour, a queued pad blinks green, a playing pad pulses green.",
      rig: "Columns 1 to 4 are Deck A's drums, bass, vocals and melody. Columns 5 to 8 are Deck B's. The five rows are the five cue points of the song on that deck. The colour is the section: violet for an intro or outro, yellow for a build, red for a drop, blue for a breakdown. A dark pad means that stem is silent there.",
      care: "A playing pad is green, so its section colour is gone: remember which row you started. The colours as they look on the pads have not been checked yet.",
    },
    scene: {
      name: "Scene Launch (5)",
      does: "Starts every clip in that row, on every track, together. A column whose slot in that row is empty stops.",
      rig: "Starts both decks' pads in that row in phase with each other. It is how lesson 4 changes section and the second way out of a mess in lesson 10.",
      care: "It also restarts a deck you had stopped on purpose, where the room can hear it if the crossfader is in the middle.",
    },
    clipstop: {
      name: "Clip Stop (8)",
      does: "Stops whatever is playing in that column, at the next bar line.",
      rig: "The other half of every swap: the new pad on one deck and Clip Stop on the other, in the same bar, so they trade places on the bar line.",
    },
    stopall: {
      name: "Stop All Clips",
      does: "Stops every clip.",
      rig: "Silence in one press. For the end of a set.",
    },
    select: {
      name: "Track Selectors (8) and Master",
      does: "Selects a track, so the Device Control knobs follow the devices on it. Held with Shift, the eight selectors set how long a pad waits: None, 8 Bars, 4 Bars, 2 Bars, 1 Bar, 1/4, 1/8, 1/16.",
      rig: "The Set is written with 1 Bar, which is why a pad waits for the next bar line. The stem tracks have no devices yet, so selecting one changes nothing you can hear. The plan puts a filter on each stem; then selecting a column would put its filter under the Device knobs.",
      care: "Shift + selector 1 is None: pads then start the instant you touch them, off the beat. If pads stop waiting for the bar, hold Shift and press selector 5.",
    },
    activator: {
      name: "Track Activator (1 to 8)",
      does: "Mutes or unmutes the track at once. Lit means on.",
      rig: "An instant cut of one stem and an instant return, with no wait for the bar. The app's Booth writes off on a column that is switched off, and stops counting its stem as playing.",
    },
    solo: {
      name: "Solo (S)",
      does: "Solos the track.",
      rig: "With the Solo switch on Live's Main track set to Cue, this sends the stem to the headphones (outputs 3/4) and leaves the speakers alone. That is how you hear the next song before the room does (lesson 8).",
      care: "A Set the app writes comes up with Cue Out on 1/2, the speakers, and the switch on Solo. Until you set Cue Out to 3/4 and click the switch to Cue, this button silences every other track in the room. Do it after every Open in Live, before you play.",
    },
    arm: {
      name: "Record Arm",
      does: "Arms the track for recording.",
      rig: "Not used. Leave all eight off. To record a take, use the record button in the app's Booth: it sets up its own recording track.",
    },
    ab: {
      name: "Crossfade Assign (A|B)",
      does: "Moves the track between side A, side B and neither.",
      rig: "Already set by the app: columns 1 to 4 on A, columns 5 to 8 on B.",
      care: "If one stem ignores the crossfader, this button was pressed. Press it until it matches the rest of its deck.",
    },
    faders: {
      name: "Track faders (8)",
      does: "The volume of each track. They act at once, with no wait for the bar.",
      rig: "The real instrument. Drums and bass down for a phrase is a breakdown you made yourself (lesson 3). With a fader at the bottom, the app's Booth writes down on that column and stops counting its stem as playing.",
    },
    master: {
      name: "Master fader and Cue Level",
      does: "The master fader is the volume of everything going to the speakers. Cue Level is the headphone volume.",
      rig: "Set the master once and leave it. Cue Level is yours to ride.",
    },
    xfader: {
      name: "Crossfader",
      does: "Fades between the tracks on side A and the tracks on side B.",
      rig: "Hard left, only Deck A reaches the room. Hard right, only Deck B. What plays on the other deck can then only be heard in the headphones, which is what makes cueing safe. One hand on it is the rescue in lesson 10.",
    },
    device: {
      name: "Device Control knobs (8) and their buttons",
      does: "Turn the first eight controls of the device on the selected track. The buttons step to the next device or the next eight controls, switch the device on and off, and lock the knobs to it.",
      rig: "Nothing to turn yet: the stem tracks carry no devices. This is the gap the plan closes with a filter on every stem.",
    },
    transport: {
      name: "Play, Record, Session",
      does: "Play starts and stops the whole Set. Record records into the Arrangement. Session records new clips.",
      rig: "Play: once at the start, then never. It stops both decks dead (lesson 1 lets you find that out safely). Leave Record and Session alone and use the app's record button.",
    },
    tempo: {
      name: "Tempo, Tap Tempo, Nudge, Metronome",
      does: "The Tempo knob and Tap Tempo change the Set's tempo. Nudge pushes it faster or slower while held. Metronome switches the click.",
      rig: "Every clip is stretched to the Set's one tempo, so both decks always move together. There is nothing to beat-match and nothing to nudge. The metronome is useful for counting phrases in lesson 2.",
    },
    nav: {
      name: "Bank Select arrows, Bank, Shift",
      does: "The arrows move the pads' 8 × 5 window by one track or one scene. With Bank on they move it by 8 tracks or 5 scenes. Holding Shift turns the pads into a map where each pad is one whole 8 × 5 block: amber is the one you are on, green has something playing, red has clips and nothing playing.",
      rig: "A page of your Set is exactly 5 scenes, so with Bank on, the down arrow is the next page: the next two songs. Songs 1 and 2 are on page 1, songs 3 and 4 on page 2.",
      care: "With Bank off the arrows move one row or one column, and the pads no longer line up with a page or with the decks. To the right of the stems sit two muted full-mix tracks and the two returns. If the pads look wrong, hold Shift and pick your page from the map.",
    },
  };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function repeat(parent, n, cls, label) {
    for (let i = 0; i < n; i++) parent.appendChild(el("span", cls, label ? label(i) : undefined));
  }
  function zone(id, label, cls) {
    const z = el("button", "zone " + (cls || ""));
    z.type = "button";
    z.dataset.id = id;
    z.appendChild(el("span", "zone-label", label));
    return z;
  }

  // A drawing of the surface, not to scale: every group of controls is one thing to click.
  function render(host) {
    host.textContent = "";
    const board = el("div", "apc");
    const left = el("div", "apc-left");
    const right = el("div", "apc-right");

    const strip = function (main, side) {
      const row = el("div", "apc-strip");
      row.appendChild(main);
      if (side) row.appendChild(side);
      else row.appendChild(el("span", "apc-side-gap"));
      left.appendChild(row);
    };

    const knobs = zone("knobs", "Assignable knobs · Pan / Sends / User", "zone-wide");
    const knobRow = el("div", "apc-cells");
    repeat(knobRow, 8, "knob");
    knobs.appendChild(knobRow);
    strip(knobs);

    const pads = zone("pads", "Clip Launch pads", "zone-wide");
    const padGrid = el("div", "apc-pads");
    const tones = ["intro", "build", "drop", "break", "last"];
    tones.forEach((tone) => repeat(padGrid, 8, "mini-pad sec-" + tone));
    pads.appendChild(padGrid);
    const scene = zone("scene", "Scene", "zone-side");
    const sceneCol = el("div", "apc-col");
    repeat(sceneCol, 5, "mini-btn");
    scene.appendChild(sceneCol);
    strip(pads, scene);

    const rows = [
      ["clipstop", "Clip Stop", "mini-btn", null, "stopall", "Stop all"],
      ["select", "Track Selectors", "mini-btn", null, null, null],
      ["activator", "Track Activator", "mini-btn lit", (i) => String(i + 1), null, null],
      ["solo", "Solo", "mini-btn", () => "S", null, null],
      ["arm", "Record Arm", "mini-btn", () => "●", null, null],
      ["ab", "Crossfade Assign", "mini-btn", () => "A|B", null, null],
    ];
    rows.forEach((r) => {
      const z = zone(r[0], r[1], "zone-wide");
      const cells = el("div", "apc-cells");
      repeat(cells, 8, r[2], r[3]);
      z.appendChild(cells);
      let side = null;
      if (r[4]) {
        side = zone(r[4], r[5], "zone-side");
        const one = el("div", "apc-col");
        repeat(one, 1, "mini-btn");
        side.appendChild(one);
      }
      strip(z, side);
    });

    const faders = zone("faders", "Track faders", "zone-wide");
    const faderRow = el("div", "apc-cells");
    repeat(faderRow, 8, "mini-fader");
    faders.appendChild(faderRow);
    const master = zone("master", "Master · Cue", "zone-side");
    const masterCol = el("div", "apc-col");
    masterCol.appendChild(el("span", "knob"));
    masterCol.appendChild(el("span", "mini-fader"));
    master.appendChild(masterCol);
    strip(faders, master);

    const tempo = zone("tempo", "Tempo · Tap · Nudge · Metronome");
    const tempoRow = el("div", "apc-cells");
    repeat(tempoRow, 4, "mini-btn");
    tempoRow.appendChild(el("span", "knob"));
    tempo.appendChild(tempoRow);
    right.appendChild(tempo);

    const device = zone("device", "Device Control");
    const deviceKnobs = el("div", "apc-knobgrid");
    repeat(deviceKnobs, 8, "knob");
    device.appendChild(deviceKnobs);
    const deviceButtons = el("div", "apc-cells");
    repeat(deviceButtons, 8, "mini-btn");
    device.appendChild(deviceButtons);
    right.appendChild(device);

    const transport = zone("transport", "Play · Record · Session");
    const transportRow = el("div", "apc-cells");
    repeat(transportRow, 3, "mini-btn big", (i) => ["▶", "●", "◉"][i]);
    transport.appendChild(transportRow);
    right.appendChild(transport);

    const nav = zone("nav", "Shift · Bank · arrows");
    const navRow = el("div", "apc-cells");
    repeat(navRow, 6, "mini-btn", (i) => ["Shift", "Bank", "▲", "▼", "◀", "▶"][i]);
    nav.appendChild(navRow);
    right.appendChild(nav);

    const xfader = zone("xfader", "Crossfader");
    xfader.appendChild(el("span", "mini-xf"));
    right.appendChild(xfader);

    board.appendChild(left);
    board.appendChild(right);
    // The explanation sits above the drawing, so it stays in view while you click around.
    const detail = el("div", "apc-detail");
    host.appendChild(detail);
    host.appendChild(board);

    function show(id) {
      const c = CONTROLS[id];
      board.querySelectorAll(".zone").forEach((z) => z.classList.toggle("selected", z.dataset.id === id));
      detail.textContent = "";
      detail.appendChild(el("h3", "", c.name));
      const add = function (label, text, cls) {
        if (!text) return;
        const p = el("p", cls || "");
        p.appendChild(el("strong", "", label + " "));
        p.appendChild(document.createTextNode(text));
        detail.appendChild(p);
      };
      add("In Live:", c.does);
      add("On this rig:", c.rig);
      add("Careful:", c.care, "care");
    }
    board.addEventListener("click", function (event) {
      const z = event.target.closest(".zone");
      if (z) show(z.dataset.id);
    });
    show("pads");
  }

  return { CONTROLS: CONTROLS, render: render };
});
