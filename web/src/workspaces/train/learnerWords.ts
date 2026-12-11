// The words the interface uses for each way a brain learns (`LearnerKind`).
// A new brain always learns step by step: one brain that makes nudged
// attempts. Brains trained earlier by evolution (a population of variations)
// keep their own words. The screens are the same for both: only these words
// change. Pure, so they can be tested.
import type { LearnerKind } from "../../api/types";

/**
 * How it learned, as a tag on a brain: "evolution" for a brain trained the
 * earlier way; null for step by step, the only way a new brain learns.
 */
export function learnerTag(kind: LearnerKind | undefined | null): { text: string; tip: string } | null {
  if (kind !== "evolution") return null;
  return {
    text: "evolution",
    tip: "Trained the earlier way, by evolution: many variations of the brain tried the courses and the brain moved toward the ones that did better.",
  };
}

export interface LearnerWords {
  /** What a generation is (dialog title tooltip, "How it works"). */
  generation: string;
  /** The arena's view of many robots: switch label, its tooltip, and the word in the Replay tag. */
  swarmLabel: string;
  swarmTip: string;
  swarmWord: string;
  /** "16 variations" / "16 attempts". */
  many(n: number): string;
  /** Under the outcome of a many-robot replay. */
  reachedOf(reached: number, n: number): string;
  /** Score chart series. */
  scoreBest: string;
  scoreMean: string;
  /** Score chart tooltip (after the formula). */
  scoreTip: string;
  /** Tooltip on "practice per second". */
  practiceTip(factor: string, steps: string): string;
  /** Tooltip on generated courses per generation. */
  coursesPerGenTip: string;
}

const EVOLUTION: LearnerWords = {
  generation: "Training works in generations: in each one, many variations of the brain try the courses and the best ideas are kept.",
  swarmLabel: "Variations",
  swarmTip: "Variations: the variations of the brain that training tries, as ghosts, with the best one highlighted",
  swarmWord: "variations",
  many: (n) => `${n} variation${n === 1 ? "" : "s"}`,
  reachedOf: (r, n) => `${r} of ${n} variations reached the goal`,
  scoreBest: "Best variation",
  scoreMean: "Average",
  scoreTip: "Best variation and average are over every attempt by the generation's variations; best brain is the brain itself on the generation's courses.",
  practiceTip: (f, s) => `All variations together practise ${f} faster than real time (physics steps per second: ${s})`,
  coursesPerGenTip: "How many freshly generated courses every variation of the brain tries each generation. More is fairer but slower.",
};

const STEP_BY_STEP: LearnerWords = {
  generation: "Training works in generations: in each one, the brain makes a set of attempts with small random nudges, then learns from what happened at every moment of them.",
  swarmLabel: "Attempts",
  swarmTip: "Attempts: the brain trying with small random nudges, as it does while it trains, as ghosts, with the best brain (no nudges) highlighted",
  swarmWord: "attempts",
  many: (n) => `${n} attempt${n === 1 ? "" : "s"}`,
  reachedOf: (r, n) => `${r} of ${n} attempts reached the goal`,
  scoreBest: "Best attempt",
  scoreMean: "Average attempt",
  scoreTip: "Best attempt and average attempt are over the generation's practice attempts, made with small random nudges; best brain is the brain without nudges on the generation's courses.",
  practiceTip: (f, s) => `All its attempts together practise ${f} faster than real time (physics steps per second: ${s})`,
  coursesPerGenTip: "How many freshly generated courses it practises on each generation; its attempts are made on these and on the ticked saved courses. More is fairer but slower.",
};

export function learnerWords(kind: LearnerKind | undefined | null): LearnerWords {
  return kind === "reinforcement" ? STEP_BY_STEP : EVOLUTION;
}
