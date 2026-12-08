// The words the interface uses for each way a brain learns (`LearnerKind`).
// Evolution trains a population of variations; step by step trains one brain
// that makes nudged attempts. The screens are the same for both: only these
// words change. Pure, so the choices can be tested.
import type { LearnerKind } from "../../api/types";

export interface LearnerChoice {
  kind: LearnerKind;
  /** The option's name in "How it learns". */
  label: string;
  /** One line under the name. */
  line: string;
  /** The tooltip: what it does, in more words. */
  tip: string;
}

export const LEARNER_CHOICES: LearnerChoice[] = [
  {
    kind: "evolution",
    label: "By evolution",
    line: "Many variations of the brain try the course; the brain moves toward the ones that did better.",
    tip: "Every generation, many slightly different variations of the brain each try every practice course. Each attempt gets one score, and the brain is moved toward the variations that scored higher. Works well for most robots, and can also tune the body.",
  },
  {
    kind: "reinforcement",
    label: "Step by step",
    line: "One brain tries with small random nudges and learns from what happened at every moment.",
    tip: "Every generation, the brain makes a number of attempts with small random nudges added to its motor commands. Then it learns from what happened at every moment of those attempts: commands that turned out better than expected become more likely. It gets much more to learn from per attempt than evolution does, which can help a robot that has stopped improving. It cannot tune the body.",
  },
];

/** How it learned, as a tag on a brain; null for evolution (the default, not called out). */
export function learnerTag(kind: LearnerKind | undefined | null): { text: string; tip: string } | null {
  if (kind !== "reinforcement") return null;
  return {
    text: "step by step",
    tip: "Trained step by step: one brain learned from attempts with small random nudges, at every moment, instead of by evolution.",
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
