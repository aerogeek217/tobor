// The two ways a brain can be trained (`Learner`, crates/model/src/train.rs;
// a new brain always learns step by step, evolution is for brains trained
// earlier): the fallback copy of the step-by-step settings, their limits
// (crates/model/src/validate.rs) and the checks the interface makes before a
// run starts. Pure, shared by the new-brain dialog, the mock server and tests.
import type { Learner, LearnerKind, ReinforcementConfig } from "../api/types";

/**
 * A copy of `ReinforcementConfig::default()`, used only when
 * `GET /api/reinforcement-defaults` cannot be reached (the local backend, or
 * a server that predates the route).
 */
export const FALLBACK_REINFORCEMENT_DEFAULTS: ReinforcementConfig = {
  attempts: 128,
  learning_rate: 1.0e-3,
  action_noise: 0.5,
  horizon_secs: 10.0,
  gae_lambda: 0.95,
  clip: 0.2,
  epochs: 6,
  minibatch: 4096,
  value_hidden: [64, 64],
};

/** `MIN_ATTEMPTS` / `MAX_ATTEMPTS` (train.rs). */
export const MIN_ATTEMPTS = 8;
export const MAX_ATTEMPTS = 4096;
/** `MAX_HIDDEN_LAYERS` / `MAX_HIDDEN_UNITS` (limits.rs). */
export const MAX_HIDDEN_LAYERS = 4;
export const MAX_HIDDEN_UNITS = 256;
export const MIN_MINIBATCH = 16;
export const MAX_MINIBATCH = 1 << 20;
export const MAX_EPOCHS = 64;

export const copyReinforcement = (c: ReinforcementConfig): ReinforcementConfig => ({ ...c, value_hidden: c.value_hidden.slice() });

export function learnerKind(l: Learner | undefined | null): LearnerKind {
  return l?.type === "reinforcement" ? "reinforcement" : "evolution";
}

/** The settings of a step-by-step learner, else null. */
export function reinforcementOf(l: Learner | undefined | null): ReinforcementConfig | null {
  return l?.type === "reinforcement" ? l.settings : null;
}

export interface LearnerProblem {
  field: keyof ReinforcementConfig | "body";
  message: string;
}

const finite = (v: number) => Number.isFinite(v);
const inRange = (v: number, lo: number, hi: number) => finite(v) && v >= lo && v <= hi;

/**
 * The checks `validate_train_config` makes on the step-by-step settings, in
 * the interface's words. `tunesBody` adds the rule that body tuning needs
 * evolution (the dialog never sends it; a hand-made config could still have it).
 */
export function validateReinforcement(s: ReinforcementConfig, tunesBody = false): LearnerProblem[] {
  const p: LearnerProblem[] = [];
  if (tunesBody) p.push({ field: "body", message: "Body tuning needs the earlier way of training, by variations: switch it off." });
  if (!Number.isInteger(s.attempts) || s.attempts < MIN_ATTEMPTS || s.attempts > MAX_ATTEMPTS) {
    p.push({ field: "attempts", message: `Attempts per generation must be a whole number from ${MIN_ATTEMPTS} to ${MAX_ATTEMPTS}.` });
  }
  if (!(s.learning_rate > 0 && inRange(s.learning_rate, 0, 1))) p.push({ field: "learning_rate", message: "Learning rate must be above 0 and at most 1." });
  if (!(s.action_noise > 0 && inRange(s.action_noise, 0, 2))) p.push({ field: "action_noise", message: "The size of the random nudges must be above 0 and at most 2." });
  if (!inRange(s.horizon_secs, 0.1, 60)) p.push({ field: "horizon_secs", message: "How far ahead it looks must be between 0.1 and 60 seconds." });
  if (!inRange(s.gae_lambda, 0, 1)) p.push({ field: "gae_lambda", message: "Trust in what happened must be between 0 and 1." });
  if (!(s.clip > 0 && inRange(s.clip, 0, 1))) p.push({ field: "clip", message: "The largest change per update must be above 0 and at most 1." });
  if (!Number.isInteger(s.epochs) || s.epochs < 1 || s.epochs > MAX_EPOCHS) p.push({ field: "epochs", message: `Passes per update must be a whole number from 1 to ${MAX_EPOCHS}.` });
  if (!Number.isInteger(s.minibatch) || s.minibatch < MIN_MINIBATCH || s.minibatch > MAX_MINIBATCH) {
    p.push({ field: "minibatch", message: `Moments per learning step must be a whole number from ${MIN_MINIBATCH} to ${MAX_MINIBATCH}.` });
  }
  if (s.value_hidden.length > MAX_HIDDEN_LAYERS || s.value_hidden.some((h) => !Number.isInteger(h) || h < 1 || h > MAX_HIDDEN_UNITS)) {
    p.push({ field: "value_hidden", message: `The expectation network may have at most ${MAX_HIDDEN_LAYERS} hidden layers of 1 to ${MAX_HIDDEN_UNITS} neurons.` });
  }
  return p;
}
