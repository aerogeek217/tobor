import { describe, expect, it } from "vitest";
import type { BodySearchSummary, BodyVariant, TrainConfig } from "../../api/types";
import { FALLBACK_REINFORCEMENT_DEFAULTS, copyReinforcement } from "../../model/learner";
import { FALLBACK_TRAIN_DEFAULTS, toForm, validateForm } from "./configForm";
import { FALLBACK_SEARCH_DEFAULTS, copySearch } from "./searchModel";
import {
  FIXED_REASONS,
  brainChangeHolds,
  changedConfig,
  fixedChanges,
  fixedSettings,
  formChanged,
  sameValue,
  searchChanged,
  searchChangeHolds,
  trainedInRound,
} from "./settingsChange";

const copy = <T,>(x: T): T => JSON.parse(JSON.stringify(x)) as T;
const steps: TrainConfig = copy(FALLBACK_TRAIN_DEFAULTS);
const evolution: TrainConfig = { ...copy(FALLBACK_TRAIN_DEFAULTS), learner: { type: "evolution" }, population: 128, sigma: 0.05, learning_rate: 0.03, weight_decay: 0.001, fixed_test_courses: false, practice_courses: null, seed: 42 };
const library = [
  { id: "a", role: "train" },
  { id: "b", role: "test" },
];

describe("which settings are fixed after the start, and why", () => {
  it("locks the seed and the brain's layers and clock, and for the step-by-step learner its second network and starting values", () => {
    expect(fixedSettings(evolution)).toEqual(["seed", "hidden", "clock_hz"]);
    expect(fixedSettings(steps)).toEqual(["seed", "hidden", "clock_hz", "value_hidden", "learning_rate", "action_noise"]);
    expect(FIXED_REASONS.seed).toBe("The seed cannot be changed once training has started. Reset the brain to train with another.");
    expect(FIXED_REASONS.learning_rate).toMatch(/only says where training starts/);
  });

  it("says, as validate_train_config_change does, every fixed setting that differs", () => {
    expect(fixedChanges(steps, copy(steps))).toEqual([]);
    // Everything else may differ.
    const free = copy(steps);
    free.population = 64;
    free.courses_per_gen += 1;
    free.terrain.max_difficulty = 0.8;
    free.max_episode_secs += 1;
    free.eval_tries = 3;
    if (free.learner.type === "reinforcement") free.learner.settings.attempts = 64;
    expect(fixedChanges(steps, free)).toEqual([]);
    const one = (f: (c: TrainConfig) => void) => {
      const c = copy(steps);
      f(c);
      return fixedChanges(steps, c);
    };
    expect(one((c) => (c.seed += 1))).toEqual([FIXED_REASONS.seed]);
    expect(one((c) => (c.brain.hidden = [8]))).toEqual([FIXED_REASONS.hidden]);
    expect(one((c) => (c.brain.clock_hz += 0.5))).toEqual([FIXED_REASONS.hidden]);
    expect(one((c) => (c.fixed_test_courses = !c.fixed_test_courses))).toEqual(["Which test courses are used cannot be changed once training has started. Reset the brain to train with another."]);
    expect(one((c) => (c.body = { range: 0.2 } as unknown as TrainConfig["body"]))).toHaveLength(1);
    expect(one((c) => (c.learner = { type: "evolution" }))).toEqual(["The way the brain learns cannot be changed once training has started. Reset the brain to train with another."]);
    const rl = (f: (s: NonNullable<Extract<TrainConfig["learner"], { type: "reinforcement" }>["settings"]>) => void) =>
      one((c) => {
        if (c.learner.type === "reinforcement") f(c.learner.settings);
      });
    expect(rl((s) => (s.learning_rate *= 0.5))).toEqual([FIXED_REASONS.learning_rate]);
    expect(rl((s) => (s.action_noise *= 0.5))).toEqual([FIXED_REASONS.action_noise]);
    expect(rl((s) => (s.value_hidden = [8]))).toEqual([FIXED_REASONS.value_hidden]);
  });
});

describe("what the change dialog sends", () => {
  it("sends the form over the settings in force and never a changed fixed setting", () => {
    const form = toForm(steps, library);
    // The user tries to change the fixed ones too (the dialog locks them; this is the safety net).
    form.numbers.seed = 99;
    form.numbers.clock_hz = 4;
    form.hidden = "8";
    form.valueHidden = "16";
    form.reinforcement = { ...form.reinforcement, learning_rate: 0.5, action_noise: 0.1, attempts: 256 };
    form.numbers.max_episode_secs = 60;
    form.features = ["flat", "gap"];
    const sent = changedConfig(form, steps);
    expect(fixedChanges(steps, sent)).toEqual([]);
    expect(sent.max_episode_secs).toBe(60);
    expect(sent.terrain.features).toEqual(["flat", "gap"]);
    expect(sent.learner.type === "reinforcement" && sent.learner.settings.attempts).toBe(256);
    expect(sent.body).toBeNull();
  });

  it("keeps a brain that learns by evolution learning that way, with the form's evolution settings", () => {
    const form = toForm(evolution, library);
    expect(form.evolution).toEqual({ population: 128, sigma: 0.05, learning_rate: 0.03, weight_decay: 0.001 });
    form.evolution = { population: 256, sigma: 0.02, learning_rate: 0.01, weight_decay: 0 };
    const sent = changedConfig(form, evolution);
    expect(sent.learner).toEqual({ type: "evolution" });
    expect([sent.population, sent.sigma, sent.learning_rate, sent.weight_decay]).toEqual([256, 0.02, 0.01, 0]);
    // Its seed and its own test courses stay, whatever a new brain would use.
    expect(sent.seed).toBe(42);
    expect(sent.fixed_test_courses).toBe(false);
    expect(fixedChanges(evolution, sent)).toEqual([]);
    // Unchanged, the form sends the same settings (the practice courses named as the library implied them).
    const same = changedConfig(toForm(evolution, library), evolution);
    expect({ ...same, practice_courses: null, use_library_courses: true }).toEqual(evolution);
    expect(same.practice_courses).toEqual(["a"]);
  });

  it("checks evolution's settings for such a brain, and not the step-by-step ones", () => {
    const form = toForm(evolution, library);
    expect(validateForm(form, "evolution")).toEqual([]);
    form.evolution.population = 7;
    form.evolution.sigma = 0;
    expect(validateForm(form, "evolution").map((p) => p.field)).toEqual(["evo.population", "evo.sigma"]);
    const odd = toForm(evolution, library);
    odd.evolution.population = 130;
    odd.evolution.weight_decay = 2;
    expect(validateForm(odd, "evolution").map((p) => p.field)).toEqual(["evo.weight_decay"]);
  });

  it("knows when nothing changed", () => {
    const a = toForm(steps, library);
    expect(formChanged(a, toForm(steps, library))).toBe(false);
    const b = toForm(steps, library);
    b.numbers.eval_every += 1;
    expect(formChanged(a, b)).toBe(true);
    // Changed and changed back: nothing to send.
    b.numbers.eval_every -= 1;
    expect(formChanged(a, b)).toBe(false);
    const s = copySearch(FALLBACK_SEARCH_DEFAULTS);
    expect(searchChanged(FALLBACK_SEARCH_DEFAULTS, s)).toBe(false);
    s.changes.wheels = true;
    expect(searchChanged(FALLBACK_SEARCH_DEFAULTS, s)).toBe(true);
    expect(sameValue({ a: 1, b: [1, { c: 2 }] }, { b: [1, { c: 2 }], a: 1 })).toBe(true);
    expect(sameValue({ a: 1 }, { a: 1, b: undefined })).toBe(true);
    expect(sameValue([1], { 0: 1 })).toBe(false);
    expect(copyReinforcement(FALLBACK_REINFORCEMENT_DEFAULTS)).toEqual(FALLBACK_REINFORCEMENT_DEFAULTS);
  });
});

describe("when a change holds", () => {
  it("for a brain: from its next generation, or when a stopped one trains again", () => {
    expect(brainChangeHolds("running").line).toBe("Applies from the next generation.");
    expect(brainChangeHolds("paused").line).toBe("Applies from the next generation.");
    expect(brainChangeHolds("stopped").line).toBe("Applies when training goes on.");
  });

  const v = (id: number, scores: BodyVariant["scores"] = []): BodyVariant =>
    ({ id, parent: id === 0 ? null : 0, born: 0, changes: [], retired: null, removed: false, restored: null, generations: 0, stats: { mass: 1, width: 1, height: 1, power: 1, change: 0 }, parts: 1, joints: 0, sensors: 0, scores }) as BodyVariant;
  const sc = (round: number, generations: number) => ({ round, generations, rank: 1, score: { n: 32, completion: 0.5, progress: 0.5, tries: 5, always: 0, ever: 0 } });

  it("for a search: from the next round once a living body has trained in this one, else at once", () => {
    // Round 3 in progress (2 done), began at 100, ends at 150.
    const summary: Pick<BodySearchSummary, "round" | "variants" | "start_generation" | "round_end" | "config"> = {
      round: 2,
      start_generation: 0,
      round_end: 150,
      config: FALLBACK_SEARCH_DEFAULTS,
      variants: [v(0, [sc(1, 50), sc(2, 100)]), v(3, [sc(2, 100)])],
    };
    expect(trainedInRound(summary, [100, 100])).toBe(false);
    expect(trainedInRound(summary, [100, 112])).toBe(true);
    expect(searchChangeHolds(summary, [130, 100]).line).toBe("Applies from round 4, to all bodies together.");
    expect(searchChangeHolds(summary, [100, 100]).line).toBe("Applies at once, from round 3, to all bodies together.");
    // A new search, started from a brain at 1500: nothing trained yet.
    const fresh = { ...summary, round: 0, start_generation: 1500, round_end: 1550, variants: [v(0), v(1)] };
    expect(searchChangeHolds(fresh, [1500, 1500]).line).toBe("Applies at once, from round 1, to all bodies together.");
    expect(searchChangeHolds(fresh, [1510, 1500]).line).toBe("Applies from round 2, to all bodies together.");
  });
});

describe("the living bodies' generations, to tell whether the round has begun", () => {
  it("reads them from the runs list, else as the search last counted them, and leaves out retired and removed bodies", async () => {
    const { livingGenerations } = await import("./NewRunForm");
    const body = (id: number, p: Partial<BodyVariant> = {}) => ({ id, parent: id ? 0 : null, born: 0, changes: [], retired: null, removed: false, restored: null, generations: 100, stats: { mass: 1, width: 1, height: 1, power: 1, change: 0 }, parts: 1, joints: 0, sensors: 0, scores: [], ...p }) as BodyVariant;
    const detail = {
      summary: { variants: [body(0), body(1, { retired: 2 }), body(2, { removed: true, retired: 3 }), body(3)] },
      bodies: [0, 1, 3].map((v) => ({ variant: v, run_id: `b${v}` })),
    } as unknown as Parameters<typeof livingGenerations>[0];
    const runs = [{ id: "b0", generation: 130 }] as unknown as Parameters<typeof livingGenerations>[1];
    expect(livingGenerations(detail, runs)).toEqual([130, 100]);
  });
});
