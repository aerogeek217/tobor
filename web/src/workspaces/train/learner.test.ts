// The second learner ("step by step") in the interface: form <-> config for
// both learners, the limits of validate.rs, and the words each learner uses.
import { describe, expect, it } from "vitest";
import type { RunSummary, TrainConfig } from "../../api/types";
import { FALLBACK_BODY_DEFAULTS } from "../../model/body";
import { FALLBACK_REINFORCEMENT_DEFAULTS, MAX_ATTEMPTS, MIN_ATTEMPTS, validateReinforcement } from "../../model/learner";
import { LocalBackend, type KeyValueStore } from "../../api/backend";
import { advancedFieldsFor, FALLBACK_TRAIN_DEFAULTS, fromForm, REINFORCEMENT_FIELDS, toForm, validateForm } from "./configForm";
import { LEARNER_CHOICES, learnerTag, learnerWords } from "./learnerWords";
import { brainRow, brainRowText, robotTraining, trainingShort, trainingText } from "./robotStatus";

const base = (): TrainConfig => JSON.parse(JSON.stringify(FALLBACK_TRAIN_DEFAULTS)) as TrainConfig;
const steps = (): TrainConfig => ({ ...base(), learner: { type: "reinforcement", settings: { ...FALLBACK_REINFORCEMENT_DEFAULTS, attempts: 256, value_hidden: [32] } } });

describe("form <-> config, by evolution", () => {
  it("is the default and sends evolution with no settings", () => {
    const f = toForm(base());
    expect(f.learner).toBe("evolution");
    expect(fromForm(f, base()).learner).toEqual({ type: "evolution" });
  });
  it("keeps body tuning", () => {
    const f = { ...toForm(base()), tuneBody: true };
    expect(fromForm(f, base()).body).toEqual(FALLBACK_BODY_DEFAULTS);
  });
  it("starts the step-by-step settings from the given defaults, so switching shows them", () => {
    const d = { ...FALLBACK_REINFORCEMENT_DEFAULTS, attempts: 64 };
    const f = toForm(base(), [], FALLBACK_BODY_DEFAULTS, d);
    expect(f.reinforcement.attempts).toBe(64);
    expect(f.valueHidden).toBe("64, 64");
  });
});

describe("form <-> config, step by step", () => {
  it("round-trips its settings", () => {
    const c = steps();
    const f = toForm(c);
    expect(f.learner).toBe("reinforcement");
    expect(f.valueHidden).toBe("32");
    expect(fromForm(f, base()).learner).toEqual(c.learner);
  });
  it("sends what was edited, rounding whole numbers", () => {
    const f = toForm(base());
    f.learner = "reinforcement";
    f.reinforcement = { ...f.reinforcement, attempts: 99.6, action_noise: 0.3, learning_rate: 0.001, epochs: 3.2 };
    f.valueHidden = "128 64";
    const l = fromForm(f, base()).learner;
    expect(l.type).toBe("reinforcement");
    if (l.type !== "reinforcement") return;
    expect(l.settings).toMatchObject({ attempts: 100, action_noise: 0.3, learning_rate: 0.001, epochs: 3, value_hidden: [128, 64] });
  });
  it("never sends body tuning, and switching back to evolution restores it", () => {
    const f = { ...toForm(base()), tuneBody: true, learner: "reinforcement" as const };
    expect(fromForm(f, base()).body).toBeNull();
    expect(validateForm(f).some((p) => p.field.startsWith("body"))).toBe(false);
    expect(fromForm({ ...f, learner: "evolution" }, base()).body).not.toBeNull();
  });
  it("reads a step-by-step config with body tuning as body tuning off", () => {
    const c = { ...steps(), body: FALLBACK_BODY_DEFAULTS };
    expect(toForm(c).tuneBody).toBe(false);
  });
  it("does not check the population, which it does not use", () => {
    const f = { ...toForm(steps()), population: 33 };
    expect(validateForm(f)).toEqual([]);
    expect(validateForm({ ...f, learner: "evolution" }).map((p) => p.field)).toContain("population");
  });
  it("hides the settings only evolution uses", () => {
    const keys = advancedFieldsFor("reinforcement").map((d) => d.key);
    expect(keys).not.toContain("sigma");
    expect(keys).not.toContain("weight_decay");
    expect(keys).not.toContain("learning_rate");
    expect(keys).toContain("clock_hz");
    expect(advancedFieldsFor("evolution").map((d) => d.key)).toContain("sigma");
  });
  it("shows attempts, nudges and learning rate first, the rest under Advanced", () => {
    expect(REINFORCEMENT_FIELDS.filter((d) => d.main).map((d) => d.key)).toEqual(["attempts", "action_noise", "learning_rate"]);
    expect(REINFORCEMENT_FIELDS.filter((d) => !d.main).map((d) => d.key)).toEqual(["horizon_secs", "gae_lambda", "clip", "epochs", "minibatch"]);
  });
});

describe("limits of the step-by-step settings (validate.rs)", () => {
  const ok = FALLBACK_REINFORCEMENT_DEFAULTS;
  const fields = (s: typeof ok, body = false) => validateReinforcement(s, body).map((p) => p.field);
  it("accepts the defaults", () => expect(validateReinforcement(ok)).toEqual([]));
  it("checks attempts", () => {
    expect(fields({ ...ok, attempts: MIN_ATTEMPTS - 1 })).toEqual(["attempts"]);
    expect(fields({ ...ok, attempts: MAX_ATTEMPTS + 1 })).toEqual(["attempts"]);
    expect(fields({ ...ok, attempts: MIN_ATTEMPTS })).toEqual([]);
    expect(fields({ ...ok, attempts: MAX_ATTEMPTS })).toEqual([]);
  });
  it("checks every other setting at its edges", () => {
    expect(fields({ ...ok, learning_rate: 0 })).toEqual(["learning_rate"]);
    expect(fields({ ...ok, learning_rate: 1.01 })).toEqual(["learning_rate"]);
    expect(fields({ ...ok, action_noise: 0 })).toEqual(["action_noise"]);
    expect(fields({ ...ok, action_noise: 2 })).toEqual([]);
    expect(fields({ ...ok, action_noise: 2.1 })).toEqual(["action_noise"]);
    expect(fields({ ...ok, horizon_secs: 0.05 })).toEqual(["horizon_secs"]);
    expect(fields({ ...ok, horizon_secs: 60 })).toEqual([]);
    expect(fields({ ...ok, gae_lambda: 0 })).toEqual([]);
    expect(fields({ ...ok, gae_lambda: 1.2 })).toEqual(["gae_lambda"]);
    expect(fields({ ...ok, clip: 0 })).toEqual(["clip"]);
    expect(fields({ ...ok, epochs: 0 })).toEqual(["epochs"]);
    expect(fields({ ...ok, epochs: 65 })).toEqual(["epochs"]);
    expect(fields({ ...ok, minibatch: 15 })).toEqual(["minibatch"]);
    expect(fields({ ...ok, minibatch: (1 << 20) + 1 })).toEqual(["minibatch"]);
    expect(fields({ ...ok, value_hidden: [64, 64, 64, 64, 64] })).toEqual(["value_hidden"]);
    expect(fields({ ...ok, value_hidden: [257] })).toEqual(["value_hidden"]);
    expect(fields({ ...ok, value_hidden: [] })).toEqual([]);
    expect(fields({ ...ok, horizon_secs: Number.NaN })).toEqual(["horizon_secs"]);
  });
  it("says body tuning needs evolution", () => {
    expect(validateReinforcement(ok, true)[0].message).toMatch(/needs evolution/);
  });
  it("reports them in the form, in plain words", () => {
    const f = { ...toForm(steps()), reinforcement: { ...toForm(steps()).reinforcement, attempts: 4 } };
    const p = validateForm(f);
    expect(p.map((x) => x.field)).toEqual(["rl.attempts"]);
    expect(p[0].message).toBe("Attempts per generation must be a whole number from 8 to 4096.");
  });
  it("reports an expectation network that does not parse", () => {
    const f = { ...toForm(steps()), valueHidden: "big" };
    expect(validateForm(f).map((x) => x.field)).toEqual(["rl.value_hidden"]);
    expect(() => fromForm(f, base())).toThrow();
  });
});

describe("words", () => {
  it("offers evolution first, as the default, then step by step", () => {
    expect(LEARNER_CHOICES.map((c) => [c.kind, c.label])).toEqual([
      ["evolution", "By evolution"],
      ["reinforcement", "Step by step"],
    ]);
  });
  it("uses no technical names of algorithms", () => {
    const shown = (o: object) => Object.values(o).filter((v): v is string => typeof v === "string");
    const texts = [
      ...LEARNER_CHOICES.flatMap((c) => [c.label, c.line, c.tip]),
      ...REINFORCEMENT_FIELDS.flatMap((d) => [d.label, d.help]),
      ...shown(learnerWords("evolution")),
      ...shown(learnerWords("reinforcement")),
      learnerTag("reinforcement")!.text,
      learnerTag("reinforcement")!.tip,
    ];
    const all = texts.join(" ").toLowerCase();
    for (const w of ["reinforcement", "proximal", "policy", "ppo", "gae", "lambda", "gradient", "epoch", "minibatch", "advantage"]) expect(all).not.toContain(w);
  });
  it("calls a step-by-step brain's many robots attempts, not variations", () => {
    const w = learnerWords("reinforcement");
    expect(w.swarmLabel).toBe("Attempts");
    expect(w.reachedOf(3, 16)).toBe("3 of 16 attempts reached the goal");
    expect(w.scoreBest).toBe("Best attempt");
    expect(w.scoreMean).toBe("Average attempt");
    for (const s of [w.generation, w.swarmTip, w.scoreTip, w.practiceTip("2×", "1k"), w.coursesPerGenTip]) expect(s.toLowerCase()).not.toContain("variation");
  });
  it("keeps evolution's words as they were", () => {
    const w = learnerWords("evolution");
    expect(w.swarmLabel).toBe("Variations");
    expect(w.reachedOf(3, 16)).toBe("3 of 16 variations reached the goal");
    expect(w.scoreBest).toBe("Best variation");
    expect(w.many(1)).toBe("1 variation");
    expect(learnerWords(undefined)).toBe(w);
  });
  it("tags only brains that did not learn by evolution", () => {
    expect(learnerTag("evolution")).toBeNull();
    expect(learnerTag(undefined)).toBeNull();
    expect(learnerTag("reinforcement")?.text).toBe("step by step");
  });
});

describe("brains are described with how they learned", () => {
  const run = (p: Partial<RunSummary>): RunSummary => ({
    id: "r",
    robot_id: "walker",
    robot_name: "Walker",
    status: "stopped",
    generation: 120,
    created_at: 1_700_000_000,
    elapsed_secs: 10,
    difficulty: 0,
    last_checkpoint: 120,
    validation_completion: 0.5,
    test_completion: null,
    champion_completion: null,
    robot_current: true,
    tunes_body: false,
  search: null,
  benchmark: null,
    learner: "reinforcement",
    ...p,
  });
  it("in status lines", () => {
    expect(trainingText(robotTraining("walker", [run({})]))).toBe("Trained step by step · 120 generations · reaches the goal in 50% of tries on new terrain");
    expect(trainingShort(robotTraining("walker", [run({})]))).toBe("trained step by step · 50% new terrain");
    expect(trainingText(robotTraining("walker", [run({ status: "running" })]))).toBe("Training now step by step · generation 120");
    expect(trainingShort(robotTraining("walker", [run({ status: "paused", validation_completion: null })]))).toBe("training step by step · gen 120");
  });
  it("but not for evolution", () => {
    expect(trainingText(robotTraining("walker", [run({ learner: "evolution" })]))).toBe("Trained · 120 generations · reaches the goal in 50% of tries on new terrain");
    expect(brainRow(run({ learner: "evolution" })).learned).toBeNull();
  });
  it("in brain rows (Train and Run)", () => {
    expect(brainRow(run({})).learned).toBe("step by step");
    expect(brainRowText(run({}))).toContain("120 generations · step by step · 50% new terrain");
  });
});

describe("local backend", () => {
  it("answers the step-by-step defaults with its own copy", async () => {
    const m = new Map<string, string>();
    const store: KeyValueStore = { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v) };
    const b = new LocalBackend(store);
    const d = await b.reinforcementDefaults();
    expect(d).toEqual(FALLBACK_REINFORCEMENT_DEFAULTS);
    d.value_hidden.push(1);
    expect(FALLBACK_REINFORCEMENT_DEFAULTS.value_hidden).toEqual([64, 64]);
  });
});
