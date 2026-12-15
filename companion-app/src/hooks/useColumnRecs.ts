import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import * as api from "../api";
import { isHeard } from "../lib/heard";
import { pageOfScene } from "../lib/pages";
import { sideOf, type DeckSide } from "../lib/roles";
import { useAppStore } from "../store";
import { useAbletonState } from "./useAbletonState";
import { useDeckMap } from "./useDeckMap";
import { useCurrentSession } from "./useSession";

const SONG_COLUMN = "mix";

/** How many recent plays to pass as journey context (trend + anti-repeat). */
const TRAILING_WINDOW = 8;

/**
 * Re-scoring per-column rec stream. The "active combo" is the bag of cells
 * currently firing in Live, derived from:
 *
 *   AbletonState.playing_clips  : track_idx → scene_idx
 *   DeckMap.columns             : role → track_idx
 *   DeckMap.cells               : list of (scene_idx, kind, track_id)
 *
 * Cross-referencing these tells us "which source-track is producing each
 * playing role right now?". The result becomes ``exclude_track_ids`` so the
 * banner doesn't recommend a track that's already in the active combo.
 *
 * The backend's ColumnRecRequest takes ``combo_stem_ids`` (stem-file ids)
 * for embedding-based combo scoring. DeckCell now carries ``stem_file_id``
 * (types.ts), so we harvest the ids from the cells that are actually
 * FIRING in Live right now and feed them as the active combo. With real
 * stem ids flowing the backend's combo-embedding scoring fires; an empty
 * combo (nothing playing) still falls back to key + BPM against master
 * tempo. No banner changes are needed — the cards just re-score.
 */
export function useColumnRecs(
  column: string,
  opts: { k?: number; planHasPicks?: boolean } = {},
) {
  const ableton = useAbletonState();
  const deckMap = useDeckMap();
  const session = useCurrentSession();

  // Trailing journey: the last TRAILING_WINDOW played tracks, most-recent
  // last, de-duplicated (keep only the latest occurrence). Feeds the
  // recommender's trend-aware vibe + soft anti-repetition.
  const trailingTrackIds = useMemo((): number[] => {
    const plays = session.data?.plays;
    if (!plays || plays.length === 0) return [];
    const seen = new Set<number>();
    const deduped: number[] = [];
    for (let i = plays.length - 1; i >= 0; i--) {
      const id = plays[i].track_id;
      if (!seen.has(id)) {
        seen.add(id);
        deduped.unshift(id);
      }
    }
    return deduped.slice(-TRAILING_WINDOW);
  }, [session.data?.plays]);

  const combo = useMemo(() => {
    const columns = deckMap.data?.columns;
    const playing = ableton.playing_clips ?? {};
    if (!columns) return { stemIds: [] as number[], excludeTracks: [] as number[] };
    const cells = deckMap.data?.cells ?? [];
    const playingSceneIdxs = new Set<number>();
    for (const trackIdx of Object.values(columns)) {
      const s = playing[trackIdx];
      if (s != null) playingSceneIdxs.add(s);
    }
    const whatLiveLetsThrough = {
      crossfader: ableton.crossfader,
      track_volumes: ableton.track_volumes,
      muted_kinds: ableton.muted_kinds,
    };
    const excludeTracks: number[] = [];
    const stemIds: number[] = [];
    for (const c of cells) {
      if (playingSceneIdxs.has(c.scene_index)) {
        excludeTracks.push(c.track_id);
        // Feed the embedding signal: the stems whose own pad is playing and
        // heard. The other deck's stems share these rows, so a row playing
        // on one column says nothing about the rest. A stem whose track is
        // off, whose fader is down or whose deck is behind the crossfader is
        // left out too. Mix cells / not-yet-analyzed stems carry a null
        // stem_file_id — skip those.
        const liveTrack = columns[c.kind];
        const isPlaying = liveTrack != null && playing[liveTrack] === c.scene_index;
        const heard = isPlaying && isHeard(c.kind, liveTrack, whatLiveLetsThrough);
        if (c.stem_file_id != null && heard) stemIds.push(c.stem_file_id);
      }
    }
    return { stemIds, excludeTracks };
  }, [
    deckMap.data,
    ableton.playing_clips,
    ableton.crossfader,
    ableton.track_volumes,
    ableton.muted_kinds,
  ]);

  const boothPage = useAppStore((s) => s.boothPage);
  const deckOfSong = useMemo(() => {
    const decks = new Map<number, DeckSide>();
    const cells = deckMap.data?.cells ?? [];
    const playing = new Set(combo.excludeTracks);
    const inFront = (trackId: number, scene: number) =>
      playing.has(trackId) || pageOfScene(scene) === boothPage;
    for (const cell of cells) {
      const side = sideOf(cell.kind);
      if (side && inFront(cell.track_id, cell.scene_index) && !decks.has(cell.track_id)) {
        decks.set(cell.track_id, side);
      }
    }
    return decks;
  }, [deckMap.data, combo.excludeTracks, boothPage]);
  const songsOnDecks = column === SONG_COLUMN ? [...deckOfSong.keys()] : [];

  // Is there ANY context to score against? With nothing playing, no trailing
  // plays and no master tempo, every feature the scorer needs is absent —
  // `combine` renormalizes over zero computable features and returns 0.0 for
  // every candidate, so all five role columns come back with the SAME
  // arbitrary tracks at score 0.00. That is the exact state the Booth opens
  // in. Callers use this to fall back to the plan instead of rendering five
  // identical unscored lists.
  //
  // Live reports a tempo whenever it runs, so until something has played a
  // plan with picks counts for more than the tempo alone.
  const nothingPlayedYet = combo.excludeTracks.length === 0 && trailingTrackIds.length === 0;
  const planIsTheBetterContext = nothingPlayedYet && (opts.planHasPicks ?? false);
  const hasContext =
    combo.stemIds.length > 0
    || trailingTrackIds.length > 0
    || ((ableton.tempo ?? 0) > 0 && !planIsTheBetterContext);

  const query = useQuery({
    // Cache key includes the combo so it re-runs on combo change.
    queryKey: [
      "recommend",
      "by-column",
      column,
      combo.stemIds.slice().sort(),
      combo.excludeTracks.slice().sort(),
      Math.round(ableton.tempo ?? 0),
      opts.k ?? 5,
      trailingTrackIds,
      songsOnDecks,
    ],
    queryFn: () =>
      api.recommendByColumn({
        column,
        combo_stem_ids: combo.stemIds,
        master_bpm: ableton.tempo ?? null,
        k: opts.k ?? 5,
        exclude_track_ids: combo.excludeTracks,
        trailing_track_ids: trailingTrackIds.length > 0 ? trailingTrackIds : undefined,
        deck_track_ids: songsOnDecks,
      }),
    // Refetch on combo change; otherwise stale-cache for 30s.
    staleTime: 30_000,
    refetchOnWindowFocus: false,
    // Nothing to score against → don't ask. Saves 5 pointless round-trips
    // per idle Booth render and keeps the zero-score list off screen.
    enabled: hasContext,
  });

  return { ...query, hasContext, deckOfSong };
}
