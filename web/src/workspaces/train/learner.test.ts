// The learners in the interface: a new brain always learns step by step
// (form <-> config), the limits of validate.rs, the words each learner uses,
// and the "evolution" tag on brains trained the earlier way.
import { describe, expect, it } from "vitest";
import type { RunSummary, TrainConfig } from "../../api/types";
import { FALLBACK_BODY_DEFAULTS } from "../../model/body";
import { FALLBACK_REINFORCEMENT_DEFAULTS, MAX_ATTEMPTS, MIN_ATTEMPTS, validateReinforcement } from "../../model/learner";
import { LocalBackend, type KeyValueStore } from "../../api/backend";
import { ADVANCED_FIELDS, FALLBACK_TRAIN_DEFAULTS, fromForm, REINFORCEMENT_FIELDS, toForm, validateForm } from "./configForm";
import { learnerTag, learnerWords } from "./learnerWords";
import { brainRow, brainRowText, robotTraining, trainingShort, trainingText } from "./robotStatus";

const base = (): TrainConfig => JSON.parse(JSON.stringify(FALLBACK_TRAIN_DEFAULTS)) as TrainConfig;
const steps = (): TrainConfig => ({ ...base(), learner: { type: "reinforcement", settings: { ...FALLBACK_REINFORCEMENT_DEFAULTS, attempts: 256, value_hidden: [32] } } });
/** The server's own defaults: `TrainConfig::default()` still learns by evolution. */
const serverDefaults = (): TrainConfig => ({ ...base(), learner: { type: "evolution" } });

describe("a new brain always learns step by step", () => {
  it("from the fallback defaults", () => {
    expect(FALLBACK_TRAIN_DEFAULTS.learner).toEqual({ type: "reinforcement", settings: FALLBACK_REINFORCEMENT_DEFAULTS });
    expect(fromForm(toForm(base()), base()).learner).toEqual({ type: "reinforcement", settings: FALLBACK_REINFORCEMENT_DEFAULTS });
  });
  it("even when the server's defaults say evolution", () => {
    const d = serverDefaults();
    const c = fromForm(toForm(d), d);
    expect(c.learner).toEqual({ type: "reinforcement", settings: FALLBACK_REINFORCEMENT_DEFAULTS });
    expect(c.body).toBeNull();
  });
  it("even from a config that learned by evolution and tuned its body", () => {
    const d = { ...serverDefaults(), body: FALLBACK_BODY_DEFAULTS };
    const c = fromForm(toForm(d), d);
    expect(c.learner.type).toBe("reinforcement");
    expect(c.body).toBeNull();
  });
  it("starts its settings from the given defaults when the config has none", () => {
    const d = { ...FALLBACK_REINFORCEMENT_DEFAULTS, attempts: 64 };
    const f = toForm(serverDefaults(), [], d);
    expect(f.reinforcement.attempts).toBe(64);
    expect(f.valueHidden).toBe("64, 64");
    const l = fromForm(f, serverDefaults()).learner;
    expect(l.type === "reinforcement" && l.settings.attempts).toBe(64);
  });
  it("round-trips its settings", () => {
    const c = steps();
    const f = toForm(c);
    expect(f.valueHidden).toBe("32");
    expect(fromForm(f, base()).learner).toEqual(c.learner);
  });
  it("sends what was edited, rounding whole numbers", () => {
    const f = toForm(base());
    f.reinforcement = { ...f.reinforcement, attempts: 99.6, action_noise: 0.3, learning_rate: 0.001, epochs: 3.2 };
    f.valueHidden = "128 64";
    const l = fromForm(f, base()).learner;
    expect(l.type).toBe("reinforcement");
    if (l.type !== "reinforcement") return;
    expect(l.settings).toMatchObject({ attempts: 100, action_noise: 0.3, learning_rate: 0.001, epochs: 3, value_hidden: [128, 64] });
  });
  it("keeps the evolution-only settings of the base as they are, without showing them", () => {
    const d = { ...serverDefaults(), population: 64, sigma: 0.1, learning_rate: 0.03, weight_decay: 0.004 };
    expect(fromForm(toForm(d), d)).toMatchObject({ population: 64, sigma: 0.1, learning_rate: 0.03, weight_decay: 0.004 });
    const keys: string[] = ADVANCED_FIELDS.map((d) => d.key);
    for (const k of ["sigma", "learning_rate", "weight_decay"]) expect(keys).not.toContain(k);
    expect(keys).toContain("clock_hz");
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
  it("says body tuning needs evolution (the mock server's check)", () => {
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
  it("uses no technical names of algorithms", () => {
    const shown = (o: object) => Object.values(o).filter((v): v is string => typeof v === "string");
    const texts = [
      ...REINFORCEMENT_FIELDS.flatMap((d) => [d.label, d.help]),
      ...shown(learnerWords("evolution")),
      ...shown(learnerWords("reinforcement")),
      learnerTag("evolution")!.text,
      learnerTag("evolution")!.tip,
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
  it("tags only brains trained by evolution", () => {
    expect(learnerTag("reinforcement")).toBeNull();
    expect(learnerTag(undefined)).toBeNull();
    expect(learnerTag("evolution")?.text).toBe("evolution");
    expect(learnerTag("evolution")?.tip).toMatch(/earlier way, by evolution/);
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
  const evo = (p: Partial<RunSummary> = {}) => run({ learner: "evolution", ...p });
  it("in status lines, when it learned by evolution", () => {
    expect(trainingText(robotTraining("walker", [evo()]))).toBe("Trained by evolution · 120 generations · reaches the goal in 50% of tries on new terrain");
    expect(trainingShort(robotTraining("walker", [evo()]))).toBe("trained by evolution · 50% new terrain");
    expect(trainingText(robotTraining("walker", [evo({ status: "running" })]))).toBe("Training now by evolution · generation 120");
    expect(trainingShort(robotTraining("walker", [evo({ status: "paused", validation_completion: null })]))).toBe("training by evolution · gen 120");
  });
  it("but not for step by step", () => {
    expect(trainingText(robotTraining("walker", [run({})]))).toBe("Trained · 120 generations · reaches the goal in 50% of tries on new terrain");
    expect(brainRow(run({})).learned).toBeNull();
    expect(brainRowText(run({}))).not.toContain("step by step");
  });
  it("in brain rows", () => {
    expect(brainRow(evo()).learned).toBe("evolution");
    expect(brainRowText(evo())).toContain("120 generations · evolution · 50% new terrain");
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
