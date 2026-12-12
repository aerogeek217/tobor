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

/** What "skip to newest" would show now: a generation of the brain on screen, or (a body search) the body in training. */
export type SkipTarget = { kind: "generation"; generation: number } | { kind: "body" };

/**
 * The newest brain when it is not the one on screen, for "skip to newest":
 * the generation training has reached while it trains; once training has
 * stopped its final saved brain (which can be a little older than an attempt
 * recorded just before the stop). Null when the newest is on screen, or
 * nothing is.
 */
export function newerGeneration(shown: number | null, newest: number | null, status: RunStatus | null): number | null {
  if (shown === null || newest === null || newest === shown) return null;
  if (status !== "stopped" && newest < shown) return null;
  return newest;
}

/**
 * The "skip to newest" button of the playback bar: its label (the generation
 * it goes to) and its tooltip. `follow`: the arena moves on by itself when
 * the attempt on screen ends, so the button is the way out of a long attempt.
 */
export function skipWords(p: { target: SkipTarget | null; shown: number | null; follow: boolean; status: RunStatus | null }): { label: string | null; tip: string } {
  const { target, shown, follow, status } = p;
  if (!target) return { label: null, tip: "Skip to the newest brain. The one playing is the newest." };
  if (target.kind === "body") return { label: null, tip: "Skip to the body the search is training now. It is shown by itself when this attempt ends." };
  const playing = shown !== null ? ` Generation ${shown} is playing.` : "";
  const label = String(target.generation);
  if (status === "stopped") return { label, tip: `Skip to the final saved brain, generation ${target.generation}.${playing}` };
  return { label, tip: `Skip to the newest brain, generation ${target.generation}.${playing}${follow ? " It plays by itself when this attempt ends." : ""}` };
}
