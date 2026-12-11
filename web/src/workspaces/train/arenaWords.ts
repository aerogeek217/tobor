// Words for which brain the arena shows and which is the newest. A replay is
// a recorded attempt by a brain at one generation; while it plays, training
// may make newer brains, so the one on screen is not always the newest.
import type { RunStatus } from "../../api/types";

/**
 * The session's newest brain right now: the generation training has reached,
 * or once training has stopped its final saved brain (null if none is saved).
 */
export function newestGeneration(status: RunStatus | null, generation: number | null, lastCheckpoint: number | null | undefined): number | null {
  if (status === "stopped") return lastCheckpoint ?? null;
  return generation;
}

/**
 * The brain word in the Replay tag for the best brain of a generation:
 * "newest brain" only when it is the session's newest at this moment.
 */
export function brainWord(shown: number, newest: number | null, status: RunStatus | null): string {
  if (newest === null || shown !== newest) return "best brain";
  return status === "stopped" ? "final brain" : "newest brain";
}

/**
 * A note shown with Live on when the brain on screen is not the newest: the
 * newest plays next, when this replay ends. Once training has stopped that is
 * its final saved brain (which can be a little older than an attempt recorded
 * just before the stop). Null when the newest is shown or Live is off (the
 * "Show newest" button says it then, see `showNewestWords`).
 */
export function newerBrainNote(p: { shown: number; newest: number | null; follow: boolean; status: RunStatus | null }): { text: string; tip: string } | null {
  const { shown, newest, follow, status } = p;
  if (!follow || newest === null || newest === shown) return null;
  if (status === "stopped") {
    return {
      text: `Final: generation ${newest} · plays next`,
      tip: `You are watching generation ${shown} to the end. Training has stopped, and its final saved brain, generation ${newest}, plays as soon as this attempt ends. Click to play it now.`,
    };
  }
  if (newest < shown) return null;
  return {
    text: `Newer: generation ${newest} · plays next`,
    tip: `You are watching generation ${shown} to the end. Training has made a newer brain since then, generation ${newest}. With Live on, the newest brain plays as soon as this attempt ends. Click to play it now.`,
  };
}

/** The "Show newest" button (Live off, a newer brain exists while training). */
export function showNewestWords(shown: number, newest: number): { text: string; tip: string } {
  return {
    text: `Show newest (${newest})`,
    tip: `You are watching generation ${shown}. Show the newest brain, generation ${newest}, now, without turning Live on.`,
  };
}
