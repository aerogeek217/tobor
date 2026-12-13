// Words for which brain the arena shows and which is the newest. A replay is
// a recorded attempt by a brain at one generation; while it plays, training
// may make newer brains, so the one on screen is not always the newest.
import type { EndReason, RunStatus } from "../../api/types";

/**
 * The session's newest brain right now: the generation training has reached,
 * or once training has stopped its final saved brain (null if none is saved).
 */
export function newestGeneration(status: RunStatus | null, generation: number | null, lastCheckpoint: number | null | undefined): number | null {
  if (status === "stopped") return lastCheckpoint ?? null;
  return generation;
}

/**
 * The word in the Replay tag before "brain N", for the best brain of a
 * generation: "newest" only when it is the session's newest at this moment.
 */
export function brainWord(shown: number, newest: number | null, status: RunStatus | null): string {
  if (newest === null || shown !== newest) return "best";
  return status === "stopped" ? "final" : "newest";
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
  if (target.kind === "body") return { label: null, tip: "Skip to the body that is training now. It is shown by itself when this attempt ends." };
  const playing = shown !== null ? ` Brain ${shown} is playing.` : "";
  const label = String(target.generation);
  if (status === "stopped") return { label, tip: `Skip to brain ${target.generation}, the final saved one.${playing}` };
  return { label, tip: `Skip to brain ${target.generation}, the newest.${playing}${follow ? " It plays by itself when this attempt ends." : ""}` };
}

/** Plain outcome of an attempt. */
export const END_LABEL: Record<EndReason, string> = {
  reached: "Reached the goal",
  fell: "Fell over",
  stalled: "Got stuck",
  time_up: "Ran out of time",
  out_of_bounds: "Left the course",
};

/**
 * How it moved, in words: body posture, feet, motor commands. Words carry the
 * meaning (a bare "grip 47%" read as a failing grade); the percentage is in
 * the tooltip.
 */
export function gaitWords(gait: { upright: number; grip: number; smooth: number }): Array<{ label: string; word: string; value: number; title: string }> {
  const pick = (v: number, good: string, ok: string, poor: string) => (v >= 0.75 ? good : v >= 0.45 ? ok : poor);
  return [
    { label: "body", word: pick(gait.upright, "upright", "leans a little", "leans or bobs a lot"), value: gait.upright, title: "Upright and at its designed height" },
    { label: "feet", word: pick(gait.grip, "planted", "slide a little", "slide a lot"), value: gait.grip, title: "Feet or wheels on the ground without skating or spinning" },
    { label: "motors", word: pick(gait.smooth, "smooth", "a bit jerky", "jerky"), value: gait.smooth, title: "Steadiness of the motor commands" },
  ];
}
