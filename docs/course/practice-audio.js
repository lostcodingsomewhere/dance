/* Practice audio: the clock, and four small synthesized songs.
 *
 * Nothing here is a recording. Each stem is a pattern played on oscillators
 * and filtered noise, so the page needs no audio files and every stem can be
 * started, stopped and mixed on its own, the way the stems are on the rig.
 *
 * The clock is the audio clock. One sixteenth note at a time it asks the
 * engine to tick, then schedules what that tick sounds like a little ahead.
 */
(function (root, factory) {
  root.PracticeAudio = factory(root.PracticeEngine);
})(typeof self !== "undefined" ? self : this, function (E) {
  "use strict";

  const MINOR = [0, 2, 3, 5, 7, 8, 10];
  // i, VI, III, VII: two bars each, eight bars in all.
  const PROG = [0, 5, 2, 6];

  const HOOK_NIGHT = [
    [[0, 4, 3], [4, 4, 2], [6, 5, 2], [8, 4, 4], [12, 2, 4]],
    [[0, 2, 6], [8, 1, 3], [12, 0, 4]],
  ];
  const HOOK_TIDE = [
    [[2, 4, 2], [5, 4, 3], [8, 2, 2], [11, 2, 3], [14, 0, 2]],
    [[0, 2, 8], [10, 1, 2], [12, 0, 4]],
  ];
  const HOOK_GLASS = [
    [[0, 0, 4], [6, 2, 4], [12, 4, 4]],
    [[0, 4, 12]],
  ];

  // tonic is the MIDI note the chords are built on (57 = A below middle C).
  const SOUNDS = {
    night: { tonic: 57, kit: "four", bass: "offbeat", lead: "arp", hook: HOOK_NIGHT, vowel: "ah" },
    night_remix: { tonic: 57, kit: "broken", bass: "synco", lead: "stab", hook: HOOK_NIGHT, vowel: "ah" },
    low_tide: { tonic: 52, kit: "deep", bass: "long", lead: "pad", hook: HOOK_TIDE, vowel: "oh" },
    glass: { tonic: 58, kit: "four", bass: "offbeat", lead: "bell", hook: HOOK_GLASS, vowel: "ee" },
  };
  const VOWELS = { ah: [800, 1200], oh: [500, 900], ee: [340, 2200] };
  // The filters take a different amount out of each vowel; this evens them up.
  const VOWEL_GAIN = { ah: 2.1, oh: 1.3, ee: 2.2 };

  function degree(tonic, d) {
    const oct = Math.floor(d / 7);
    return tonic + MINOR[((d % 7) + 7) % 7] + 12 * oct;
  }
  function hz(midi) {
    return 440 * Math.pow(2, (midi - 69) / 12);
  }

  function createAudio(engine, hooks) {
    const cb = hooks || {};
    let ctx = null;
    let nodes = null;
    let noiseBuf = null;
    let timer = null;
    let nextTime = 0;
    let bpm = 124;
    let soundOn = true;
    let meterData = null;

    function stepDur() {
      return 60 / bpm / E.STEPS_PER_BEAT;
    }

    function build() {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      if (!Ctor) return false;
      ctx = new Ctor();
      const out = ctx.createGain();
      out.gain.value = soundOn ? 0.75 : 0;
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -10;
      limiter.knee.value = 6;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.12;
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      meterData = new Float32Array(analyser.fftSize);
      const room = ctx.createGain();
      // The headphones: before the fader and the crossfader, and thin, so it never sounds like the room.
      const cue = ctx.createGain();
      cue.gain.value = 0.55;
      const cueHigh = ctx.createBiquadFilter();
      cueHigh.type = "highpass";
      cueHigh.frequency.value = 420;
      const cueLow = ctx.createBiquadFilter();
      cueLow.type = "lowpass";
      cueLow.frequency.value = 3600;
      room.connect(limiter);
      cue.connect(cueHigh);
      cueHigh.connect(cueLow);
      cueLow.connect(limiter);
      // The meter listens before the sound switch, so it still moves with the sound off.
      limiter.connect(analyser);
      limiter.connect(out);
      out.connect(ctx.destination);
      const cols = E.COLS.map(() => {
        const input = ctx.createGain();
        const toRoom = ctx.createGain();
        const toCue = ctx.createGain();
        toRoom.gain.value = 0;
        toCue.gain.value = 0;
        input.connect(toRoom);
        input.connect(toCue);
        toRoom.connect(room);
        toCue.connect(cue);
        return { input: input, toRoom: toRoom, toCue: toCue };
      });
      nodes = { out: out, analyser: analyser, cols: cols };
      noiseBuf = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
      const data = noiseBuf.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
      applyLevels(true);
      return true;
    }

    function applyLevels(hard) {
      if (!ctx) return;
      const t = ctx.currentTime;
      nodes.cols.forEach((col, c) => {
        const room = engine.level(c);
        const cue = engine.state.cols[c].cue ? 1 : 0;
        if (hard) {
          col.toRoom.gain.setValueAtTime(room, t);
          col.toCue.gain.setValueAtTime(cue, t);
        } else {
          col.toRoom.gain.setTargetAtTime(room, t, 0.012);
          col.toCue.gain.setTargetAtTime(cue, t, 0.012);
        }
      });
    }

    // ── Voices ──────────────────────────────────────────────────────────────

    function kick(t, out, o) {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(o.hi, t);
      osc.frequency.exponentialRampToValueAtTime(o.lo, t + 0.1);
      g.gain.setValueAtTime(o.gain || 0.95, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + o.len);
      osc.connect(g);
      g.connect(out);
      osc.start(t);
      osc.stop(t + o.len + 0.03);
      noise(t, out, "highpass", 3000, 0.7, 0.12, 0.012);
    }
    function noise(t, out, type, freq, q, gain, len) {
      const src = ctx.createBufferSource();
      src.buffer = noiseBuf;
      const f = ctx.createBiquadFilter();
      f.type = type;
      f.frequency.value = freq;
      f.Q.value = q;
      const g = ctx.createGain();
      g.gain.setValueAtTime(gain, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + len);
      src.connect(f);
      f.connect(g);
      g.connect(out);
      src.start(t, Math.random() * 0.5);
      src.stop(t + len + 0.03);
    }
    // One oscillator through a low-pass filter. `o.cutEnd` sweeps the filter over the note.
    function tone(t, out, o) {
      const osc = ctx.createOscillator();
      const f = ctx.createBiquadFilter();
      const g = ctx.createGain();
      osc.type = o.type;
      osc.frequency.value = hz(o.midi);
      if (o.detune) osc.detune.value = o.detune;
      f.type = "lowpass";
      f.Q.value = o.q || 1;
      f.frequency.setValueAtTime(o.cut, t);
      if (o.cutEnd) f.frequency.exponentialRampToValueAtTime(o.cutEnd, t + o.len);
      const attack = o.attack || 0.004;
      const release = o.release || 0.04;
      const hold = Math.max(o.len - release, attack + 0.001);
      g.gain.setValueAtTime(0.0001, t);
      g.gain.linearRampToValueAtTime(o.gain, t + attack);
      g.gain.setValueAtTime(o.gain, t + hold);
      g.gain.linearRampToValueAtTime(0.0001, t + hold + release);
      osc.connect(f);
      f.connect(g);
      g.connect(out);
      osc.start(t);
      osc.stop(t + hold + release + 0.02);
    }
    // A sawtooth through two band-pass filters: close enough to a voice to be the part people recognise.
    function voice(t, out, midi, len, vowel, gain) {
      const osc = ctx.createOscillator();
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      const env = ctx.createGain();
      osc.type = "sawtooth";
      osc.frequency.value = hz(midi);
      lfo.frequency.value = 5.5;
      lfoGain.gain.setValueAtTime(0, t);
      lfoGain.gain.linearRampToValueAtTime(hz(midi) * 0.007, t + Math.min(0.25, len));
      lfo.connect(lfoGain);
      lfoGain.connect(osc.frequency);
      VOWELS[vowel].forEach((freq, i) => {
        const f = ctx.createBiquadFilter();
        const g = ctx.createGain();
        f.type = "bandpass";
        f.frequency.value = freq;
        f.Q.value = 7;
        g.gain.value = i === 0 ? 1 : 0.7;
        osc.connect(f);
        f.connect(g);
        g.connect(env);
      });
      const release = 0.07;
      const hold = Math.max(len - release, 0.04);
      env.gain.setValueAtTime(0.0001, t);
      const peak = gain * VOWEL_GAIN[vowel];
      env.gain.linearRampToValueAtTime(peak, t + 0.03);
      env.gain.setValueAtTime(peak, t + hold);
      env.gain.linearRampToValueAtTime(0.0001, t + hold + release);
      env.connect(out);
      osc.start(t);
      lfo.start(t);
      osc.stop(t + hold + release + 0.02);
      lfo.stop(t + hold + release + 0.02);
    }

    // ── Stems ───────────────────────────────────────────────────────────────

    function chordAt(sound, bar) {
      const d = PROG[Math.floor(bar / 2) % 4];
      return [degree(sound.tonic, d), degree(sound.tonic, d + 2), degree(sound.tonic, d + 4)];
    }

    function drums(sound, section, bar, step, t, out) {
      const kit = sound.kit;
      const full = section === "drop" || section === "last";
      const k = kit === "deep" ? { hi: 140, lo: 42, len: 0.34 } : kit === "broken" ? { hi: 195, lo: 56, len: 0.24 } : { hi: 170, lo: 48, len: 0.3 };
      if (step % 4 === 0) kick(t, out, k);
      if (kit === "broken" && full && step === 14 && bar % 2 === 1) kick(t, out, { hi: k.hi, lo: k.lo, len: k.len, gain: 0.7 });
      if (step % 4 === 2) noise(t, out, "highpass", 7500, 0.7, full ? 0.2 : 0.1, full ? 0.09 : 0.04);
      if (full && step % 2 === 1 && kit !== "deep") noise(t, out, "highpass", 9000, 0.7, 0.06, 0.025);
      if (kit === "broken" && full && (step === 3 || step === 11)) tone(t, out, { type: "sine", midi: 50, cut: 900, len: 0.09, gain: 0.3 });
      if (kit === "deep" && section !== "intro" && (step === 6 || step === 9 || step === 15)) tone(t, out, { type: "triangle", midi: 62, cut: 1500, len: 0.07, gain: 0.2 });
      if (section !== "intro" && (step === 4 || step === 12)) noise(t, out, "bandpass", kit === "broken" ? 2100 : 1500, 1.2, 0.3, 0.13);
      if (section === "build") {
        // A snare roll that doubles up towards the end of the phrase.
        const roll = bar >= 6 ? true : bar >= 4 ? step % 2 === 0 : false;
        if (roll) noise(t, out, "bandpass", 1900, 0.9, 0.06 + 0.2 * ((bar * 16 + step) / 128), 0.07);
      }
      if (section === "last" && step % 2 === 0) noise(t, out, "highpass", 10500, 0.7, 0.05, 0.03);
      if (full && bar === 0 && step === 0) noise(t, out, "highpass", 5200, 0.7, 0.22, 0.9);
    }

    function bass(sound, section, bar, step, t, out) {
      let root = degree(sound.tonic - 12, PROG[Math.floor(bar / 2) % 4]);
      if (root > sound.tonic - 5) root -= 12;
      let hit = null;
      if (sound.bass === "offbeat") {
        if (step % 4 === 2) hit = { len: 2, oct: 0 };
        if (section === "last" && step === 15) hit = { len: 1, oct: 1 };
      } else if (sound.bass === "synco") {
        if (step === 3 || step === 10 || step === 14) hit = { len: 2, oct: 0 };
        if (step === 6) hit = { len: 3, oct: 0 };
        if (step === 11) hit = { len: 1, oct: 1 };
      } else {
        if (step === 2) hit = { len: 6, oct: 0 };
        if (step === 10) hit = { len: 4, oct: 0 };
        if (step === 14) hit = { len: 2, oct: bar % 2 };
      }
      if (!hit) return;
      const len = hit.len * stepDur() * 0.92;
      const midi = root + 12 * hit.oct;
      tone(t, out, { type: sound.bass === "synco" ? "square" : "sawtooth", midi: midi, cut: 950, cutEnd: 320, q: 5, len: len, gain: sound.bass === "synco" ? 0.24 : sound.bass === "long" ? 0.26 : 0.34, release: 0.03 });
      tone(t, out, { type: "sine", midi: midi, cut: 2000, len: len, gain: 0.3, release: 0.03 });
    }

    function other(sound, section, bar, step, t, out) {
      const notes = chordAt(sound, bar);
      const rise = section === "build" ? (bar * 16 + step) / 128 : 0;
      const bright = { intro: 750, build: 750 + 2600 * rise, drop: 2700, break: 1150, last: 3300 }[section];
      const barLen = 16 * stepDur();
      const padChord = function (cut, gain) {
        notes.forEach((n, i) => tone(t, out, { type: "sawtooth", midi: n, detune: i * 6 - 6, cut: cut, len: barLen * 0.98, gain: gain, attack: 0.25, release: 0.22 }));
      };
      const pluck = function (midi, gain) {
        tone(t, out, { type: "sawtooth", midi: midi, cut: bright, cutEnd: Math.max(bright * 0.3, 240), q: 2, len: 0.16, gain: gain, release: 0.06 });
      };
      if (sound.lead === "arp") {
        const every = section === "intro" || section === "break" ? 2 : 1;
        if (step % every === 0) {
          const n = notes[[0, 1, 2, 1][(step / every) % 4]];
          pluck(n + 12 + (section === "last" && step % 4 === 3 ? 12 : 0), 0.15);
        }
        if (section === "break" && step === 0) padChord(900, 0.05);
      } else if (sound.lead === "stab") {
        const hits = section === "intro" ? [0, 6] : section === "break" ? [] : [0, 3, 6, 10, 12];
        if (hits.indexOf(step) >= 0) notes.forEach((n) => tone(t, out, { type: "square", midi: n + 12, cut: bright, cutEnd: 420, q: 1.5, len: 0.13, gain: 0.075, release: 0.05 }));
        if (section === "break") {
          if (step === 0) padChord(950, 0.05);
          if (step % 4 === 2) pluck(notes[2] + 12, 0.1);
        }
      } else if (sound.lead === "pad") {
        if (step === 0) padChord(Math.max(bright * 0.55, 500), 0.06);
        if (section !== "intro" && step % 2 === 0) pluck(notes[[2, 1, 0, 1][(step / 2) % 4]] + 12, 0.11);
      } else {
        if (step === 0) padChord(1000, 0.04);
        if (step % 3 === 0) {
          const n = notes[(step / 3) % 3] + 12;
          tone(t, out, { type: "triangle", midi: n, cut: 5000, len: 0.3, gain: 0.16, release: 0.2 });
          tone(t, out, { type: "sine", midi: n + 12, cut: 6000, len: 0.18, gain: 0.05, release: 0.1 });
        }
      }
    }

    function vocals(sound, section, bar, step, t, out) {
      const d = PROG[Math.floor(bar / 2) % 4];
      const top = sound.tonic + 12 + 9;
      const pitch = function (offset) {
        let m = degree(sound.tonic + 12, d + offset);
        while (m > top) m -= 12;
        return m;
      };
      const sing = function (offset, steps, gain) {
        voice(t, out, pitch(offset), steps * stepDur() * 0.95, sound.vowel, gain);
      };
      if (section === "break") {
        if (step === 0) sing(bar % 2 === 0 ? 4 : 2, 14, 0.3);
        return;
      }
      if (section === "build") {
        if (bar === 7) {
          if (step % 2 === 0) sing(4, 1.6, 0.22 + 0.02 * step);
          return;
        }
        if (bar % 2 === 1) return;
      }
      sound.hook[bar % 2].forEach((note) => {
        if (note[0] !== step) return;
        sing(note[1], note[2], 0.42);
        if (section === "last") sing(note[1] + 2, note[2], 0.2);
      });
    }

    const STEMS = { drums: drums, bass: bass, vocals: vocals, other: other };

    function scheduleStep(info, t) {
      engine.state.cols.forEach((col, c) => {
        if (!col.clip || !E.hasContent(c, col.clip.row)) return;
        const sound = SOUNDS[engine.songAt(col.clip.page, c)];
        if (!sound) return;
        STEMS[E.colRole(c)](sound, E.ROWS[col.clip.row], engine.barInLoop(c, info.bar), info.stepInBar, t, nodes.cols[c].input);
      });
    }

    // ── Clock ───────────────────────────────────────────────────────────────

    function pump() {
      if (!ctx || !engine.state.playing) return;
      // A hidden tab only gets a timer about once a second, so schedule further ahead there.
      const ahead = document.hidden ? 1.5 : 0.06;
      if (nextTime < ctx.currentTime) nextTime = ctx.currentTime + 0.03;
      while (nextTime < ctx.currentTime + ahead) {
        const info = engine.tick();
        if (!info) break;
        if (cb.onStep) cb.onStep(info, nextTime);
        if (!engine.state.playing) break;
        scheduleStep(info, nextTime);
        nextTime += stepDur();
      }
    }

    function start() {
      if (!ctx && !build()) return false;
      if (ctx.state === "suspended") ctx.resume();
      if (!timer) timer = setInterval(pump, 15);
      return true;
    }

    engine.on(function (type, data) {
      if (type === "change" || type === "reset") applyLevels(type === "reset");
      if (type === "transport" && data && ctx) nextTime = ctx.currentTime + 0.06;
    });

    return {
      start: start,
      ready: function () {
        return !!ctx && ctx.state === "running";
      },
      now: function () {
        return ctx ? ctx.currentTime : 0;
      },
      bpm: function () {
        return bpm;
      },
      setBpm: function (value) {
        bpm = value;
      },
      soundOn: function () {
        return soundOn;
      },
      setSound: function (on) {
        soundOn = !!on;
        if (ctx) nodes.out.gain.setTargetAtTime(soundOn ? 0.75 : 0, ctx.currentTime, 0.02);
      },
      // Loudness of the mix right now, 0 to about 1, whether or not the sound is switched on. Drives the meter.
      level: function () {
        if (!ctx) return 0;
        nodes.analyser.getFloatTimeDomainData(meterData);
        let sum = 0;
        for (let i = 0; i < meterData.length; i++) sum += meterData[i] * meterData[i];
        return Math.sqrt(sum / meterData.length);
      },
    };
  }

  return { createAudio: createAudio, SOUNDS: SOUNDS };
});
