"""OSC client — sends commands to AbletonOSC.

AbletonOSC routes Live API calls through OSC addresses like
``/live/song/start_playing`` and ``/live/clip_slot/fire``. The full address
map: https://github.com/ideoforms/AbletonOSC

This wrapper exposes typed methods for the operations we actually use, so
callers don't pass raw OSC strings.
"""

from __future__ import annotations

import logging
from typing import Any

from pythonosc import udp_client

logger = logging.getLogger(__name__)


# Default AbletonOSC ports
ABLETON_RECEIVE_PORT = 11000  # Live listens here (our outgoing)
ABLETON_SEND_PORT = 11001     # Live sends here (our incoming)


class AbletonOSCClient:
    """Send-only OSC client for AbletonOSC.

    All methods are fire-and-forget over UDP. AbletonOSC will respond on a
    separate port — see :class:`AbletonOSCListener` for the receive side.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = ABLETON_RECEIVE_PORT) -> None:
        self.host = host
        self.port = port
        self._client = udp_client.SimpleUDPClient(host, port)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def play(self) -> None:
        self._send("/live/song/start_playing")

    def stop(self) -> None:
        self._send("/live/song/stop_playing")

    def continue_playing(self) -> None:
        self._send("/live/song/continue_playing")

    def set_tempo(self, bpm: float) -> None:
        self._send("/live/song/set/tempo", bpm)

    # ------------------------------------------------------------------
    # Clip slots (track_index, scene_index are 0-based)
    # ------------------------------------------------------------------

    def fire_clip(self, track: int, scene: int) -> None:
        """Trigger the clip in (track, scene)."""
        self._send("/live/clip_slot/fire", track, scene)

    def stop_clip(self, track: int, scene: int) -> None:
        self._send("/live/clip_slot/stop", track, scene)

    def stop_track(self, track: int) -> None:
        self._send("/live/track/stop_all_clips", track)

    def fire_scene(self, scene: int) -> None:
        """Trigger every clip on scene ``scene`` simultaneously (anchor mode).

        Plays the full original combination for a row of staged stems. Used
        when the user wants to play a track as-recorded instead of remixing.
        """
        self._send("/live/scene/fire", scene)

    def stop_all_clips(self) -> None:
        """Stop every playing clip without halting the transport.

        Clears the combo; the master clock keeps running so the next fired
        clip syncs cleanly. ``stop()`` (transport off) is the harder kill.
        """
        self._send("/live/song/stop_all_clips")

    def set_record_mode(self, on: bool) -> None:
        """Toggle Live's **Arrangement** Record button.

        The old docstring said "session record ... fired clips record into the
        next empty slot". That is ``session_record`` (Session Overdub), a
        different LOM property — Live's docs are explicit: ``record_mode`` is
        "1 = the Arrangement Record button is on".

        Arrangement record is the RIGHT one for capturing a DJ set (one
        continuous timeline you can export), so the address stays and the
        description is corrected. But on its own it still captures nothing:
        Live records what ARMED tracks hear, and nothing here was ever armed.
        See ``AbletonBridge.set_record``.
        """
        self._send("/live/song/set/record_mode", 1 if on else 0)

    def get_record_mode(self) -> None:
        """Read the Arrangement Record state back. Reply:
        ``/live/song/get/record_mode``."""
        self._send("/live/song/get/record_mode")

    def set_track_arm(self, track: int, armed: bool) -> None:
        """Arm/disarm a track for recording."""
        self._send("/live/track/set/arm", track, 1 if armed else 0)

    def get_track_arm(self, track: int) -> None:
        self._send("/live/track/get/arm", track)

    def set_track_monitoring_state(self, track: int, state: int) -> None:
        """Live's ``current_monitoring_state``: 0=In, 1=Auto, 2=Off.

        The recorder wants **Off**: with Resampling input, monitoring would
        feed the captured master back into the master.
        """
        self._send("/live/track/set/current_monitoring_state", track, state)

    def set_track_input_routing_type(self, track: int, type_str: str) -> None:
        """Set a track's input source by display name (e.g. "Resampling")."""
        self._send("/live/track/set/input_routing_type", track, type_str)

    def get_track_input_routing_type(self, track: int) -> None:
        self._send("/live/track/get/input_routing_type", track)

    # Master crossfader: -1 (full A) ... 0 (center) ... +1 (full B). Lives
    # on Song.master_track.mixer_device.crossfader. Driven primarily by the
    # APC40's hardware crossfader (when tracks are assigned to A/B groups
    # via their CrossFadeAssignment); we expose the read+write so the FE
    # can mirror the value on-screen between Deck A and Deck B.
    def get_crossfader(self) -> None:
        self._send("/live/song/get/crossfader")

    def set_crossfader(self, value: float) -> None:
        self._send("/live/song/set/crossfader", float(value))

    def start_listen_crossfader(self) -> None:
        self._send("/live/song/start_listen/crossfader")

    def stop_listen_crossfader(self) -> None:
        self._send("/live/song/stop_listen/crossfader")

    # Solo/Cue mode: Live has a global toggle (master strip "Solo/Cue"
    # button) that switches every track's S button between two behaviors:
    #   0 = Solo (master mutes everything except the soloed track)
    #   1 = Cue  (soloed track routes to the Cue output / outs 3/4 — PFL)
    # Stem-DJing needs Cue. We set it on bridge init so the per-deck PFL
    # buttons in the UI Just Work without the user toggling it themselves.
    def set_solo_cue_mode(self, cue: bool) -> None:
        """DEPRECATED — this never worked and cannot work.

        ``/live/song/set/solo_cue_mode`` is not registered by AbletonOSC or by
        our fork, and Live's LOM has no writable property for the master
        Solo/Cue switch. Every call was dropped on the floor (the fork logged
        it "Unknown OSC address" 32 times). Kept only so an old caller fails
        loudly rather than silently; nothing in the bridge calls it.

        The switch must be flipped by hand in Live's master strip. Leaving it
        on Solo means the PFL buttons mute the master instead of feeding the
        cue output — see AbletonBridge.start and docs/session-1.md Part 0.
        """
        raise NotImplementedError(
            "Live's Solo/Cue switch is not settable over OSC — set it by hand "
            "in Live's master strip (see docs/session-1.md Part 0)."
        )

    # ------------------------------------------------------------------
    # Mixer
    # ------------------------------------------------------------------

    def set_track_volume(self, track: int, volume: float) -> None:
        """Set track volume. 0.0 = -inf dB, 0.85 = 0 dB, 1.0 = +6 dB."""
        self._send("/live/track/set/volume", track, volume)

    def set_track_panning(self, track: int, panning: float) -> None:
        """Pan: -1.0 (left) to +1.0 (right)."""
        self._send("/live/track/set/panning", track, panning)

    def set_track_send(self, track: int, send_index: int, level: float) -> None:
        self._send("/live/track/set/send", track, send_index, level)

    def set_track_mute(self, track: int, muted: bool) -> None:
        self._send("/live/track/set/mute", track, 1 if muted else 0)

    def set_track_solo(self, track: int, soloed: bool) -> None:
        self._send("/live/track/set/solo", track, 1 if soloed else 0)

    # Crossfade assignment: which side of the master crossfader a track
    # follows. Lives on track.mixer_device.crossfade_assign (an int enum,
    # NOT the master Song.crossfader value). Live LOM values:
    #   0 = A (left), 1 = None (always audible), 2 = B (right).
    # These match dance.als.writer's CrossFadeState/Manual values so a
    # live-loaded deck routes identically to a static .als export. Requires
    # our AbletonOSC fork's /live/track/set/crossfade_assign handler — see
    # docs/abletonosc_setup.md.
    CROSSFADE_A = 0
    CROSSFADE_NONE = 1
    CROSSFADE_B = 2

    def set_track_crossfade_assign(self, track: int, value: int) -> None:
        """Assign a track to a crossfader side. ``value`` ∈ {0=A, 1=None, 2=B}."""
        self._send("/live/track/set/crossfade_assign", track, int(value))

    def get_track_crossfade_assign(self, track: int) -> None:
        """Ask Live to push a track's crossfade_assign back via
        /live/track/get/crossfade_assign. Reply args: (track, value)."""
        self._send("/live/track/get/crossfade_assign", track)

    def set_track_name(self, track: int, name: str) -> None:
        """Rename a track in Live's session view."""
        self._send("/live/track/set/name", track, name)

    def set_track_color(self, track: int, color: int) -> None:
        """Set a track's color via Live's palette (32-bit RGB int)."""
        self._send("/live/track/set/color", track, color)

    def set_track_output_routing_type(self, track: int, type_str: str) -> None:
        """Set a track's output routing type (e.g. ``"Ext. Out"``, ``"Master"``).

        Used to route the Cue deck track to outs 3/4 instead of Master so
        previews play through headphones without leaking to the speakers.
        Available values come from Live's Preferences → Audio → Output Config.
        """
        self._send("/live/track/set/output_routing_type", track, type_str)

    def get_track_output_routing_channel(self, track: int) -> None:
        """Read back the routing Live actually applied.

        Reply: ``/live/track/get/output_routing_channel`` (track, name).
        Used to confirm the cue really landed on the headphone pair — a
        rejected set is indistinguishable from a successful one otherwise.
        """
        self._send("/live/track/get/output_routing_channel", track)

    def get_available_output_routing_channels(self, track: int) -> None:
        """Ask Live which output channels this track can actually be routed to.

        Reply: ``/live/track/get/available_output_routing_channels`` with
        ``(track, *display_names)``. Needed because the fork matches routing
        by EXACT ``display_name`` and Live's names are interface-specific —
        sending the literal ``"3/4"`` produced "Couldn't find output routing
        channel: 3/4" in Live's log and left the Cue track on Master, so every
        headphone preview played out the speakers instead.
        """
        self._send("/live/track/get/available_output_routing_channels", track)

    def set_track_output_routing_channel(self, track: int, channel: str) -> None:
        """Set a track's output routing channel (e.g. ``"3/4"``, ``"1/2"``).

        Only meaningful when output routing type is ``"Ext. Out"``. With the
        Scarlett 4i4, ``"3/4"`` is the dedicated cue bus.
        """
        self._send("/live/track/set/output_routing_channel", track, channel)

    # ------------------------------------------------------------------
    # Song-level track/scene management
    #
    # AbletonOSC exposes ``/live/song/create_audio_track`` and friends. Pass
    # ``index = -1`` to append (the AbletonOSC default). Note: AbletonOSC
    # does *not* expose a programmatic "load sample into clip slot" command —
    # Live's Python API doesn't support it. The best we can do over OSC is
    # prepare empty named/colored audio tracks; the user still drags samples
    # from Finder. See ``docs/abletonosc_setup.md`` for details.
    # ------------------------------------------------------------------

    def create_audio_track(self, index: int = -1) -> None:
        """Insert a new audio track at ``index`` (default: append)."""
        self._send("/live/song/create_audio_track", index)

    def delete_track(self, index: int) -> None:
        """Delete the track at ``index``."""
        self._send("/live/song/delete_track", index)

    def get_num_scenes(self) -> None:
        """Ask how many scenes the Set has. Reply:
        ``/live/song/get/num_scenes``.

        Needed because clip slots only exist inside scenes: creating a clip
        at a slot beyond the last scene raises ``IndexError: Index out of
        range`` inside Live and, since OSC has no error reply, looks
        identical to success from here.
        """
        self._send("/live/song/get/num_scenes")

    def create_scene(self, index: int = -1) -> None:
        """Insert a new scene at ``index`` (default: append)."""
        self._send("/live/song/create_scene", index)

    # ------------------------------------------------------------------
    # Clip slot / clip — what AbletonOSC *does* support.
    #
    # ``create_clip`` creates an EMPTY MIDI clip — there is no
    # ``load_sample`` equivalent for audio clips in the OSC API. The
    # setters below operate on a clip that already exists in the slot
    # (e.g. one the user dragged in).
    # ------------------------------------------------------------------

    def create_clip(self, track: int, slot: int, length: float) -> None:
        """Create an empty (MIDI) clip of ``length`` beats."""
        self._send("/live/clip_slot/create_clip", track, slot, length)

    def create_audio_clip(self, track: int, slot: int, path: str) -> None:
        """Load an audio sample from disk into the given clip slot.

        Live 12.0.5+. Requires our local AbletonOSC fork — see
        ``docs/abletonosc_setup.md`` (we patched ``clip_slot.py`` to register
        ``/live/clip_slot/create_audio_clip``). Errors silently in Live's log
        if the path doesn't exist, the track is frozen, the track is not an
        audio track, or the slot is recording.
        """
        self._send("/live/clip_slot/create_audio_clip", track, slot, path)

    def delete_clip(self, track: int, slot: int) -> None:
        self._send("/live/clip_slot/delete_clip", track, slot)

    def duplicate_clip_to(self, track: int, slot: int, target_track: int, target_slot: int) -> None:
        self._send("/live/clip_slot/duplicate_clip_to", track, slot, target_track, target_slot)

    def set_clip_looping(self, track: int, slot: int, looping: bool) -> None:
        self._send("/live/clip/set/looping", track, slot, 1 if looping else 0)

    def set_clip_muted(self, track: int, slot: int, muted: bool) -> None:
        self._send("/live/clip/set/muted", track, slot, 1 if muted else 0)

    def set_clip_loop_end(self, track: int, slot: int, beats: float) -> None:
        self._send("/live/clip/set/loop_end", track, slot, beats)

    def set_clip_end_marker(self, track: int, slot: int, beats: float) -> None:
        self._send("/live/clip/set/end_marker", track, slot, beats)

    def set_clip_warp(self, track: int, slot: int, warp: bool) -> None:
        self._send("/live/clip/set/warping", track, slot, 1 if warp else 0)

    def set_clip_warp_mode(self, track: int, slot: int, mode: int) -> None:
        """Set the clip's warp ALGORITHM (not whether it warps).

        Live's WarpMode enum: 0=Beats, 1=Tones, 2=Texture, 3=Re-Pitch,
        4=Complex, 6=Complex Pro. The bridge sends the mode the .als writer
        gives the same stem (``als/writer.py`` ``WARP_MODE_BY_KIND``), so a
        live-loaded stem and an exported one are stretched the same way.
        """
        self._send("/live/clip/set/warp_mode", track, slot, mode)

    # -- Warp markers -------------------------------------------------------
    #
    # Handlers from vendor/abletonosc patch 0005, checked on Live 12.4.5
    # (docs/live-compat.md, 2026-11-24). Live 12.4.3 refused a dict for
    # ``add_warp_marker``, so the patch builds a ``Live.Clip.WarpMarker``.

    def add_warp_marker(
        self, track: int, slot: int, beat_time: float, sample_time: float
    ) -> None:
        """Pin ``sample_time`` (seconds into the sample) to ``beat_time``."""
        self._send("/live/clip/add_warp_marker", track, slot, beat_time, sample_time)

    def remove_warp_marker(self, track: int, slot: int, beat_time: float) -> None:
        """Remove the warp marker at ``beat_time``."""
        self._send("/live/clip/remove_warp_marker", track, slot, beat_time)

    def get_warp_marker_times(self, track: int, slot: int) -> None:
        """Ask for the clip's grid as a flat (beat, sample, beat, sample, …).

        Reply: ``/live/clip/get/warp_marker_times``. Reading the grid back is
        what makes a repair verifiable rather than hopeful.
        """
        self._send("/live/clip/get/warp_marker_times", track, slot)

    def get_clip_length(self, track: int, slot: int) -> None:
        """Ask Live for the clip's length in BEATS.

        Reply: ``/live/clip/get/length`` with args ``(track, slot, beats)``.
        Because beats-per-second is fixed by the project tempo, a warped
        clip's beat-length is a direct readout of the tempo Live guessed for
        the sample: two clips cut from the SAME source must report the same
        length, or one of them got warped wrong.
        """
        self._send("/live/clip/get/length", track, slot)

    def set_clip_loop(
        self, track: int, slot: int, start_beats: float, end_beats: float
    ) -> None:
        """Set loop start + end (in beats). Two messages — Live needs both."""
        self._send("/live/clip/set/loop_start", track, slot, start_beats)
        self._send("/live/clip/set/loop_end", track, slot, end_beats)

    def set_clip_color(self, track: int, slot: int, color: int) -> None:
        """Set clip color via Live's palette index (0-69)."""
        self._send("/live/clip/set/color_index", track, slot, color)

    def set_clip_name(self, track: int, slot: int, name: str) -> None:
        self._send("/live/clip/set/name", track, slot, name)

    def get_clip_name(self, track: int, slot: int) -> None:
        """Ask Live to push the clip's name back via /live/clip/get/name.
        Reply args: (track, slot, name) or no reply if the slot is empty."""
        self._send("/live/clip/get/name", track, slot)

    def get_clip_property(self, clip_property: str, track: int, slot: int) -> None:
        self._send(f"/live/clip/get/{clip_property}", track, slot)

    def get_track_clip_names(self, track: int) -> None:
        """Ask Live for EVERY clip name on one track in a single reply.

        Reply addressed to ``/live/track/get/clips/name`` with args
        ``(track, name_or_nil, name_or_nil, ...)`` — one entry per clip slot,
        OSC-Nil for empty ones. Stock AbletonOSC handler.

        Prefer this over looping :meth:`get_clip_name` per slot: an empty
        slot never replies to the per-slot query, so scanning costs a full
        timeout for each empty slot — the common case. See
        ``AbletonBridge.scan_live_for_cells``."""
        self._send("/live/track/get/clips/name", track)

    def get_clip_slot_has_clip(self, track: int, slot: int) -> None:
        """Ask Live whether a clip slot currently holds a clip.

        Reply addressed to ``/live/clip_slot/get/has_clip`` with args
        ``(track, slot, 0|1)``. Used to confirm an async
        ``create_audio_clip`` actually finished populating the slot before we
        ``fire_clip`` it — otherwise the fire races the create and no-ops on
        an empty slot (the preview-never-plays bug)."""
        self._send("/live/clip_slot/get/has_clip", track, slot)

    def get_clip_is_playing(self, track: int, slot: int) -> None:
        """Ask Live whether the clip in this slot is currently playing.

        Reply addressed to ``/live/clip/get/is_playing`` with args
        ``(track, slot, 0|1)``. Used to confirm a fired preview actually
        started — compressed samples (mp3/m4a) keep decoding after the clip
        object exists, so a fire can land before the sample is ready and play
        silence; we poll this and re-fire until it's truly playing."""
        self._send("/live/clip/get/is_playing", track, slot)

    def set_clip_launch_quantization(self, track: int, slot: int, value: int) -> None:
        """Set a clip's launch quantization (overrides the global setting).

        Live's ``Clip.launch_quantization`` enum: ``0`` = ``Global``? No —
        ``0`` is *None* (fire immediately, no quantization); higher values map
        to 8 Bars … 1/32. We use ``0`` on the Cue/preview clip so previews
        fire instantly regardless of the template's GlobalQuantisation (1 Bar)
        and whether the transport is running. Requires AbletonOSC's
        ``/live/clip/set/launch_quantization`` handler; best-effort if the
        running fork doesn't expose it."""
        self._send("/live/clip/set/launch_quantization", track, slot, int(value))

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_num_tracks(self) -> None:
        """Ask Live to push the current track count to the listener port."""
        self._send("/live/song/get/num_tracks")

    def get_track_names(self) -> None:
        """Ask Live to push every track's name in one reply.

        Reply addressed to ``/live/song/get/track_names``; payload is a tuple
        of strings in track-index order. AbletonOSC also supports a range
        ``(min, max)`` but we always want all of them.
        """
        self._send("/live/song/get/track_names")

    def show_message(self, message: str) -> None:
        """Pop a status-bar message in Live (handy for user feedback)."""
        self._send("/live/api/show_message", message)

    # ------------------------------------------------------------------
    # Subscriptions — ask AbletonOSC to push state changes
    # ------------------------------------------------------------------

    def start_listen_tempo(self) -> None:
        self._send("/live/song/start_listen/tempo")

    def start_listen_beat(self) -> None:
        self._send("/live/song/start_listen/beat")

    def start_listen_is_playing(self) -> None:
        self._send("/live/song/start_listen/is_playing")

    def start_listen_playing_clip(self, track: int) -> None:
        self._send("/live/track/start_listen/playing_slot_index", track)

    def start_listen_solo(self, track: int) -> None:
        """Subscribe to a track's Solo state. AbletonOSC pushes
        ``/live/track/get/solo`` (track, 0|1) on every change AND once
        immediately on subscribe. With Solo/Cue mode = Cue this reflects
        which decks are routed to the headphone PFL bus."""
        self._send("/live/track/start_listen/solo", track)

    def stop_listen_solo(self, track: int) -> None:
        self._send("/live/track/stop_listen/solo", track)

    def start_listen_track_volume(self, track: int) -> None:
        """Subscribe to a track's fader. AbletonOSC pushes
        ``/live/track/get/volume`` (track, 0-1) on every move AND once
        immediately on subscribe. 0.0 is the bottom of the fader."""
        self._send("/live/track/start_listen/volume", track)

    def stop_listen_track_volume(self, track: int) -> None:
        self._send("/live/track/stop_listen/volume", track)

    def start_listen_track_mute(self, track: int) -> None:
        """Subscribe to a track's Track Activator. AbletonOSC pushes
        ``/live/track/get/mute`` (track, 0|1) on every change AND once
        immediately on subscribe. 1 means the track is switched off."""
        self._send("/live/track/start_listen/mute", track)

    def stop_listen_track_mute(self, track: int) -> None:
        self._send("/live/track/stop_listen/mute", track)

    def start_listen_track_meter(self, track: int) -> None:
        """Subscribe to a track's output meter level. AbletonOSC pushes
        ``/live/track/get/output_meter_level`` replies at Live's meter rate
        (~30 Hz); we throttle FE re-renders separately."""
        self._send("/live/track/start_listen/output_meter_level", track)

    def stop_listen_track_meter(self, track: int) -> None:
        self._send("/live/track/stop_listen/output_meter_level", track)

    def start_listen_clip_position(self, track: int, slot: int) -> None:
        """Subscribe to a clip's playing_position (beat-accurate playhead).
        Reply: ``/live/clip/get/playing_position`` (track, slot, beats)."""
        self._send("/live/clip/start_listen/playing_position", track, slot)

    def stop_listen_clip_position(self, track: int, slot: int) -> None:
        self._send("/live/clip/stop_listen/playing_position", track, slot)

    def set_clip_loop_start(self, track: int, slot: int, beats: float) -> None:
        """Move just the loop_start of a clip (in beats). Used by scrub —
        we set start_marker AND loop_start together so the loop wraps to
        the clicked position rather than resetting to 0."""
        self._send("/live/clip/set/loop_start", track, slot, beats)

    def set_clip_start_marker(self, track: int, slot: int, beats: float) -> None:
        """Set where the clip's playback begins on next fire. Takes effect
        only after the clip is re-fired; doesn't seek a currently-playing
        clip. ``beats`` is floating-point beats from the clip's origin."""
        self._send("/live/clip/set/start_marker", track, slot, beats)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _send(self, address: str, *args: Any) -> None:
        logger.debug("OSC → %s %s", address, args)
        self._client.send_message(address, list(args) if args else [])
