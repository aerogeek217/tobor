// Changing the settings of a training after it has started (protocol.rs,
// "Changing the settings"; validate.rs, `validate_train_config_change`):
// which settings are fixed and why, what the change dialog sends, whether
// anything changed, and when a change holds (a brain: from its next
// generation; a search: when the round in progress ends, or at once when no
// living body has trained in it). Pure, shared by the dialog, the mock server
// and tests.
import type { BodySearchConfig, BodySearchSummary, RunStatus, RunSummary, SearchDetail, TrainConfig } from "../../api/types";
import { copyReinforcement } from "../../model/learner";
import { fromForm, type ConfigForm } from "./configForm";
import { inSearch, roundBegan } from "./searchModel";

// ---------------------------------------------------------------- equality

/** Deep equality of plain JSON values (key order does not matter). */
export function sameValue(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    const bb = b as unknown[];
    return a.length === bb.length && a.every((x, i) => sameValue(x, bb[i]));
  }
  const ao = a as Record<string, unknown>;
  const bo = b as Record<string, unknown>;
  const keys = new Set([...Object.keys(ao), ...Object.keys(bo)]);
  for (const k of keys) if (!sameValue(ao[k], bo[k])) return false;
  return true;
}

// ---------------------------------------------------------------- what is fixed

const WHY = "cannot be changed once training has started. Reset the brain to train with another.";

/** The settings the dialog shows that cannot change after the start. */
export type FixedSetting = "seed" | "hidden" | "clock_hz" | "value_hidden" | "learning_rate" | "action_noise";

/** Why each is fixed, in the words of `validate_train_config_change` (its tooltip in the dialog). */
export const FIXED_REASONS: Record<FixedSetting, string> = {
  seed: `The seed ${WHY}`,
  hidden: `The brain's layers and clock ${WHY}`,
  clock_hz: `The brain's layers and clock ${WHY}`,
  value_hidden: `The layers of the learner's second network ${WHY}`,
  learning_rate: "The starting step size only says where training starts: the step has adjusted by itself since, so it cannot be changed now.",
  action_noise: "The size of the random nudges only says where training starts: the brain has learned its own since, so it cannot be changed now.",
};

/**
 * The settings shown locked when `old` is changed: the seed and the brain's
 * layers and clock always; for the step-by-step learner also its second
 * network and its two starting values. (Body tuning, the kind of learner and
 * which test courses are used are fixed too but are not in the form.)
 */
export function fixedSettings(old: Pick<TrainConfig, "learner">): FixedSetting[] {
  const always: FixedSetting[] = ["seed", "hidden", "clock_hz"];
  return old.learner.type === "reinforcement" ? [...always, "value_hidden", "learning_rate", "action_noise"] : always;
}

/** `validate_train_config_change`'s checks of the fixed settings: one message for each that differs between `old` and `next`. */
export function fixedChanges(old: TrainConfig, next: TrainConfig): string[] {
  const out: string[] = [];
  if (next.seed !== old.seed) out.push(FIXED_REASONS.seed);
  if (!sameValue(next.brain, old.brain)) out.push(FIXED_REASONS.hidden);
  if (!sameValue(next.body, old.body)) out.push(`Body tuning ${WHY}`);
  if (next.fixed_test_courses !== old.fixed_test_courses) out.push(`Which test courses are used ${WHY}`);
  const a = old.learner;
  const b = next.learner;
  if (a.type === "reinforcement" && b.type === "reinforcement") {
    if (!sameValue(a.settings.value_hidden, b.settings.value_hidden)) out.push(FIXED_REASONS.value_hidden);
    if (a.settings.learning_rate !== b.settings.learning_rate) out.push(FIXED_REASONS.learning_rate);
    if (a.settings.action_noise !== b.settings.action_noise) out.push(FIXED_REASONS.action_noise);
  } else if (a.type !== b.type) {
    out.push(`The way the brain learns ${WHY}`);
  }
  return out;
}

// ---------------------------------------------------------------- what is sent

/**
 * The settings the change dialog sends: the form over the settings in force
 * (`old`), with every fixed setting kept as it is (also those the form does
 * not show: body tuning, which test courses are used, the kind of learner).
 * A brain that learns by evolution keeps learning that way, with the form's
 * evolution settings; one that learns step by step keeps its second network
 * and its two starting values.
 */
export function changedConfig(form: ConfigForm, old: TrainConfig): TrainConfig {
  const built = fromForm(form, old);
  const out: TrainConfig = { ...built, seed: old.seed, brain: { ...old.brain, hidden: old.brain.hidden.slice() }, body: old.body, fixed_test_courses: old.fixed_test_courses };
  if (old.learner.type === "evolution") {
    const e = form.evolution;
    return { ...out, learner: { type: "evolution" }, population: Math.round(e.population), sigma: e.sigma, learning_rate: e.learning_rate, weight_decay: e.weight_decay };
  }
  const was = old.learner.settings;
  const now = built.learner.type === "reinforcement" ? built.learner.settings : copyReinforcement(was);
  return { ...out, learner: { type: "reinforcement", settings: { ...now, value_hidden: was.value_hidden.slice(), learning_rate: was.learning_rate, action_noise: was.action_noise } } };
}

/** Whether the form differs from the one it was opened with (nothing is sent otherwise). */
export const formChanged = (opened: ConfigForm, now: ConfigForm): boolean => !sameValue(opened, now);

/** Whether a search's own settings differ from those in force. */
export const searchChanged = (old: BodySearchConfig, now: BodySearchConfig): boolean => !sameValue(old, now);

// ---------------------------------------------------------------- when it holds

/** When a change holds, as one line and its tooltip. */
export interface ChangeHolds {
  line: string;
  tip: string;
}

/** A brain without a search: from its next generation; a stopped one when training goes on. */
export function brainChangeHolds(status: RunStatus): ChangeHolds {
  return status === "stopped"
    ? { line: "Applies when training goes on.", tip: "The brain trains with the new settings from the first generation the next time it trains. Nothing trained is lost." }
    : { line: "Applies from the next generation.", tip: "The generation in progress finishes with the settings it began with; the next one uses the new settings. Nothing trained is lost." };
}

/** The living bodies' generations (from the runs list, else as the search last counted them), to tell whether the round in progress has begun. */
export function livingGenerations(detail: SearchDetail, runs: readonly RunSummary[]): number[] {
  return inSearch(detail.summary.variants)
    .filter((v) => v.retired === null)
    .map((v) => {
      const runId = detail.bodies.find((b) => b.variant === v.id)?.run_id;
      return runs.find((r) => r.id === runId)?.generation ?? v.generations;
    });
}

/**
 * Whether a living body has trained in the round in progress: one of their
 * generations (`generations`) is past where the round began.
 */
export function trainedInRound(summary: Pick<BodySearchSummary, "round" | "variants" | "start_generation" | "round_end" | "config">, generations: readonly number[]): boolean {
  const began = roundBegan(summary);
  return generations.some((g) => g > began);
}

/**
 * A search: when the round in progress ends, for all its bodies together
 * ("from round N", N the round after it); at once when no living body has
 * trained in the round in progress. `generations`: the living bodies'.
 */
export function searchChangeHolds(summary: Pick<BodySearchSummary, "round" | "variants" | "start_generation" | "round_end" | "config">, generations: readonly number[]): ChangeHolds {
  const now = summary.round + 1;
  if (trainedInRound(summary, generations)) {
    return {
      line: `Applies from round ${now + 1}, to all bodies together.`,
      tip: `Round ${now} finishes as it began, so every body trains the same generations with the same settings and the comparison stays fair. Its comparison is on the old test; retiring, making new bodies and every round after it use the new settings. Nothing trained is lost.`,
    };
  }
  return {
    line: `Applies at once, from round ${now}, to all bodies together.`,
    tip: `No body has trained in round ${now} yet, so it starts with the new settings, its length included. Nothing trained is lost.`,
  };
}
