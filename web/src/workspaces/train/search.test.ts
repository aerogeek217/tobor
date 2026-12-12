import { describe, expect, it } from "vitest";
import type { BodySearchSummary, BodyVariant, RunSummary, SearchInfo, SetScore, VariantScore } from "../../api/types";
import {
  FALLBACK_SEARCH_DEFAULTS,
  activeSearch,
  bodyToFollow,
  changeWords,
  changesSentence,
  changesShort,
  copySearch,
  isProportionsOnly,
  leadCourses,
  leadWords,
  lineage,
  ordinaryRuns,
  proportionsOnly,
  protectedFor,
  roundSeries,
  roundText,
  searchSetSize,
  searchStatusText,
  searchesFor,
  stopAtText,
  treeLayout,
  validateSearch,
  watchLine,
} from "./searchModel";
import { defaultBrain, pickBrainFor, robotTraining, sessionsFor } from "./robotStatus";
import { activeRun } from "./trainStore";
import { parseRounds } from "./SearchForm";
import { BODY_CHOICES } from "./NewRunForm";

const run = (p: Partial<RunSummary>): RunSummary => ({
  id: "r",
  robot_id: "dog",
  robot_name: "Dog",
  status: "stopped",
  generation: 100,
  created_at: 1000,
  elapsed_secs: 10,
  difficulty: 0.2,
  last_checkpoint: 100,
  validation_completion: 0.5,
  test_completion: null,
  champion_completion: null,
  robot_current: true,
  tunes_body: false,
  learner: "evolution",
  search: null,
  benchmark: null,
  ...p,
});

const info = (p: Partial<SearchInfo>): SearchInfo => ({
  id: "s1",
  robot_id: "dog",
  robot_name: "Dog",
  status: "stopped",
  created_at: 2000,
  learner: "reinforcement",
  round: 3,
  training: null,
  bodies: 9,
  living: 6,
  best: 5,
  best_completion: 0.75,
  design_completion: 0.6875,
  courses: 32,
  robot_current: true,
  stop_at_round: null,
  ...p,
});

const set = (completion: number, n = 32): SetScore => ({ n, completion, progress: 0.5, tries: 9, always: completion * 0.8, ever: Math.min(1, completion * 1.1) });
const score = (round: number, completion: number, rank: number, generations = round * 50): VariantScore => ({ round, generations, score: set(completion), rank });
const variant = (p: Partial<BodyVariant>): BodyVariant => ({
  id: 0,
  parent: null,
  born: 0,
  changes: [],
  retired: null,
  generations: 0,
  stats: { mass: 18, width: 1, height: 0.6, power: 4000, change: 0 },
  parts: 9,
  joints: 8,
  sensors: 4,
  scores: [],
  ...p,
});

describe("runs that belong to a body search", () => {
  const brain = run({ id: "b1", created_at: 1 });
  const body0 = run({ id: "s1-body0", created_at: 5, search: { search: "s1", body: 0 } });
  const body3 = run({ id: "s1-body3", created_at: 6, status: "running", search: { search: "s1", body: 3 }, robot_current: false });
  const runs = [brain, body0, body3];

  it("stay out of the brain lists, the default brain and the robot's status", () => {
    expect(ordinaryRuns(runs).map((r) => r.id)).toEqual(["b1"]);
    expect(sessionsFor("dog", runs).map((r) => r.id)).toEqual(["b1"]);
    expect(defaultBrain("dog", runs)?.id).toBe("b1");
    expect(pickBrainFor("dog", runs)?.id).toBe("b1");
    // A body in training does not make the robot "training now".
    expect(robotTraining("dog", runs).kind).toBe("trained");
    expect(robotTraining("dog", [body0, body3]).kind).toBe("untrained");
    expect(activeRun(runs)).toBeUndefined();
  });
});

describe("searches", () => {
  it("lists a robot's searches newest first and finds the active one", () => {
    const list = [info({ id: "a", created_at: 1 }), info({ id: "b", created_at: 3, robot_id: "walker" }), info({ id: "c", created_at: 2, status: "paused" })];
    expect(searchesFor("dog", list).map((s) => s.id)).toEqual(["c", "a"]);
    expect(activeSearch(list)?.id).toBe("c");
    expect(activeSearch([info({})])).toBeUndefined();
  });

  it("states the best body's lead over the design in courses", () => {
    expect(leadCourses(info({}), 32)).toBeCloseTo(2);
    expect(leadWords(info({}), 32)).toBe("body 5 leads by 2 courses");
    expect(leadWords(info({ best_completion: 0.7, design_completion: 0.6 }), 32)).toBe("body 5 leads by 3.2 courses");
    expect(leadWords(info({ best: 0, best_completion: 0.7, design_completion: 0.7 }), 32)).toBe("your design leads");
    expect(leadWords(info({ best_completion: 0.6875 }), 32)).toBe("body 5 is level with your design");
    expect(leadWords(info({ best: null, best_completion: null, design_completion: null }), 32)).toBe("no comparison yet");
    // Without the set's size there is no number, but no NaN either.
    expect(leadCourses(info({}), null)).toBeNull();
    expect(leadWords(info({}), null)).toBe("body 5 leads");
  });

  it("says where a search stands", () => {
    expect(searchStatusText(info({ status: "running", training: 4 }))).toBe("Training body 4");
    expect(searchStatusText(info({ status: "running", training: 0 }))).toBe("Training your design");
    expect(searchStatusText(info({ status: "running", training: null }))).toBe("Comparing the bodies");
    expect(searchStatusText(info({ status: "paused", training: 2 }))).toBe("Paused while training body 2");
    expect(searchStatusText(info({}))).toBe("Not searching");
    expect(roundText(info({ status: "running", round: 2 }))).toBe("round 3");
    expect(roundText(info({ round: 1 }))).toBe("1 round done");
    expect(roundText(info({ round: 0 }))).toBe("no round finished yet");
    expect(stopAtText(info({}))).toBeNull();
    expect(stopAtText(info({ status: "running", round: 2, stop_at_round: 10 }))).toBe("stops after round 10");
    expect(stopAtText(info({ round: 10, stop_at_round: 10 }))).toBe("stopped by itself after round 10");
    expect(stopAtText(info({ round: 4, stop_at_round: 10 }))).toBe("would stop after round 10");
  });
});

describe("rounds and the family tree", () => {
  const summary: BodySearchSummary = {
    config: FALLBACK_SEARCH_DEFAULTS,
    round: 2,
    best: 2,
    variants: [
      variant({ id: 0, scores: [score(1, 0.5, 2), score(2, 0.55, 2)] }),
      variant({ id: 1, parent: 0, born: 0, changes: [{ type: "remove", part: 6 }], retired: 2, scores: [score(1, 0.3, 3), score(2, 0.25, 3)] }),
      variant({ id: 2, parent: 0, born: 0, changes: [{ type: "grow", part: 9, onto: 3, joint: 8 }, { type: "grow", part: 10, onto: 5, joint: 9 }], scores: [score(1, 0.6, 1), score(2, 0.65, 1)] }),
      variant({ id: 3, parent: 2, born: 1, changes: [{ type: "resize", part: 9, length: 1, radius: 0.9 }], scores: [score(2, 0.2, 4)] }),
      variant({ id: 4, parent: 2, born: 2, changes: [{ type: "add_sensor", sensor: 4, part: 0 }] }),
      variant({ id: 5, parent: 0, born: 2, changes: [{ type: "split", part: 2, new_part: 11, joint: 10 }] }),
    ],
  };

  it("gives the best body and the design round by round, in courses", () => {
    const s = roundSeries(summary);
    expect(s.map((p) => p.round)).toEqual([1, 2]);
    expect(s[1]).toMatchObject({ best: 2, n: 32, generations: 100 });
    expect(s[1].bestCourses).toBeCloseTo(20.8);
    expect(s[1].designCourses).toBeCloseTo(17.6);
    expect(searchSetSize(summary)).toBe(32);
    expect(roundSeries({ ...summary, round: 0, variants: [variant({})] })).toEqual([]);
  });

  it("lays the tree out by when bodies were made, parents always to the left", () => {
    const t = treeLayout(summary.variants);
    const at = (id: number) => t.nodes.find((n) => n.id === id)!;
    expect(at(0)).toEqual({ id: 0, col: 0, row: 0 });
    expect([at(1).col, at(2).col]).toEqual([1, 1]);
    expect(at(3).col).toBe(2);
    expect([at(4).col, at(5).col]).toEqual([3, 3]);
    for (const e of t.edges) expect(at(e.from).col).toBeLessThan(at(e.to).col);
    // Children of the design come before children of body 2 in the same column.
    expect(at(5).row).toBeLessThan(at(4).row);
    expect(t.cols).toBe(4);
    expect(t.rows).toBe(2);
    expect(t.edges).toHaveLength(5);
  });

  it("stays compact with 20 bodies", () => {
    const many: Array<Pick<BodyVariant, "id" | "parent" | "born">> = [{ id: 0, parent: null, born: 0 }];
    for (let i = 1; i < 20; i++) many.push({ id: i, parent: Math.floor((i - 1) / 2), born: Math.ceil(i / 4) });
    const t = treeLayout(many);
    expect(t.nodes).toHaveLength(20);
    expect(t.rows).toBeLessThanOrEqual(5);
    expect(new Set(t.nodes.map((n) => `${n.col}:${n.row}`)).size).toBe(20);
  });

  it("knows a body's line and its protection", () => {
    expect(lineage(summary.variants, 4)).toEqual([0, 2, 4]);
    expect(protectedFor(summary.variants[3], 2)).toBe(1);
    expect(protectedFor(summary.variants[4], 2)).toBe(2);
    expect(protectedFor(summary.variants[0], 2)).toBe(0);
    expect(protectedFor(summary.variants[1], 5)).toBe(0);
  });
});

describe("changes in plain words", () => {
  it("names each kind of change", () => {
    expect(changeWords({ type: "grow", part: 9, onto: 3, joint: 8 })).toBe("grew a new bone (part 9) on part 3, with a new motor");
    expect(changeWords({ type: "remove", part: 6 })).toBe("removed part 6 with its hinge and its sensors");
    expect(changeWords({ type: "split", part: 2, new_part: 11, joint: 10 })).toBe("cut bone 2 in two, with a new motor between the halves");
    expect(changeWords({ type: "copy_limb", from: 4, part: 12 })).toBe("copied the limb that starts at part 4");
    expect(changeWords({ type: "wheel", part: 9, onto: 1, joint: 9 })).toBe("added a wheel (part 9) on part 1, on a new spinning motor");
    expect(changeWords({ type: "add_sensor", sensor: 5, part: 0 })).toBe("added a sensor on part 0");
    expect(changeWords({ type: "remove_sensor", sensor: 2 })).toBe("removed sensor 2");
    expect(changeWords({ type: "resize", part: 3, length: 1.2, radius: 0.9 })).toBe("made part 3 20 % longer and 10 % thinner");
    expect(changeWords({ type: "resize", part: 3, length: 1, radius: 1.1 })).toBe("made part 3 10 % thicker");
  });

  it("makes a sentence and a short card label", () => {
    expect(changesSentence([])).toBe("The design you built.");
    expect(changesSentence([{ type: "remove", part: 6 }])).toBe("Removed part 6 with its hinge and its sensors.");
    expect(changesShort([])).toBe("the design");
    expect(changesShort([{ type: "grow", part: 9, onto: 3, joint: 8 }, { type: "grow", part: 10, onto: 5, joint: 9 }])).toBe("new bone, a pair");
    expect(changesShort([{ type: "resize", part: 3, length: 0.8, radius: 1 }])).toBe("part 3 shorter");
  });

  it("uses no dashes as punctuation in what it shows", () => {
    const all = [
      changesSentence([{ type: "split", part: 2, new_part: 11, joint: 10 }, { type: "copy_limb", from: 4, part: 12 }]),
      leadWords(info({}), 32),
      ...BODY_CHOICES.flatMap((c) => [c.label, c.line, c.tip]),
    ];
    for (const s of all) expect(s).not.toMatch(/[–—]| - /);
  });
});

describe("search settings", () => {
  it("defaults to the server's copy and passes its own checks", () => {
    expect(FALLBACK_SEARCH_DEFAULTS.changes.wheels).toBe(false);
    expect(validateSearch(FALLBACK_SEARCH_DEFAULTS, null)).toEqual([]);
    const c = copySearch(FALLBACK_SEARCH_DEFAULTS);
    c.changes.grow = false;
    expect(FALLBACK_SEARCH_DEFAULTS.changes.grow).toBe(true);
  });

  it("refuses what the server would refuse", () => {
    const d = FALLBACK_SEARCH_DEFAULTS;
    const fields = (c: typeof d, rounds: number | null = null) => validateSearch(c, rounds).map((p) => p.field);
    expect(fields({ ...d, variants: 1 })).toEqual(["variants"]);
    expect(fields({ ...d, variants: 17 })).toEqual(["variants"]);
    expect(fields({ ...d, stage_generations: 0 })).toEqual(["stage_generations"]);
    expect(fields({ ...d, grace: 21 })).toEqual(["grace"]);
    expect(fields({ ...d, tries: 17 })).toEqual(["tries"]);
    expect(fields({ ...d, changes: { grow: false, remove: false, split: false, copy_limb: false, wheels: false, sensors: false, resize: false } })).toEqual(["changes"]);
    expect(fields({ ...d, budget: { size: 0.9, mass: 1, power: 1 } })).toEqual(["budget"]);
    expect(fields({ ...d, max_new_parts: -1 })).toEqual(["max_new_parts"]);
    expect(fields(d, 0)).toEqual(["rounds"]);
    expect(fields(d, 2.5)).toEqual(["rounds"]);
    expect(fields(d, 3)).toEqual([]);
  });

  it("has a Proportions only shortcut that leaves exactly Resize a part on", () => {
    const c = proportionsOnly();
    expect(Object.entries(c).filter(([, on]) => on).map(([k]) => k)).toEqual(["resize"]);
    expect(Object.keys(c).sort()).toEqual(Object.keys(FALLBACK_SEARCH_DEFAULTS.changes).sort());
    expect(isProportionsOnly(c)).toBe(true);
    expect(isProportionsOnly(FALLBACK_SEARCH_DEFAULTS.changes)).toBe(false);
    expect(isProportionsOnly({ ...c, sensors: true })).toBe(false);
    expect(isProportionsOnly({ ...c, resize: false })).toBe(false);
    expect(validateSearch({ ...FALLBACK_SEARCH_DEFAULTS, changes: c }, null)).toEqual([]);
  });

  it("offers two things to do with the body: keep it or search", () => {
    expect(BODY_CHOICES.map((c) => [c.mode, c.label])).toEqual([
      ["keep", "Keep the body as it is"],
      ["search", "Search for a better body"],
    ]);
    expect(BODY_CHOICES.map((c) => c.tip).join(" ")).not.toMatch(/either way of learning|evolution/i);
  });

  it("reads the rounds field: empty means until stopped", () => {
    expect(parseRounds("")).toBeNull();
    expect(parseRounds("  ")).toBeNull();
    expect(parseRounds("4")).toBe(4);
  });
});

describe("the line above a search's arena", () => {
  it("says which body is on screen and why", () => {
    expect(watchLine({ chosen: null, status: "running", training: 2, live: true })).toMatch(/Choose a body/);
    expect(watchLine({ chosen: 0, status: "stopped", training: null, live: false })).toBe("Watching your design: attempts by its own brain, as for any brain.");
    expect(watchLine({ chosen: 3, status: "running", training: 3, live: true })).toBe("Watching body 3, which is training now: attempts by its newest brain.");
    expect(watchLine({ chosen: 3, status: "paused", training: 3, live: true })).toMatch(/paused in its training/);
    expect(watchLine({ chosen: 2, status: "running", training: 3, live: true })).toBe("Watching body 2 to the end of this attempt, then body 3, which is training now.");
    expect(watchLine({ chosen: 2, status: "running", training: null, live: true })).toMatch(/while the bodies are compared/);
    expect(watchLine({ chosen: 0, status: "running", training: 3, live: false })).toBe("Holding on your design. Body 3 is training now: turn Live on to follow it.");
    expect(watchLine({ chosen: 3, status: "running", training: 3, live: false })).toMatch(/^Holding on body 3, which is training now/);
    expect(watchLine({ chosen: 0, status: "running", training: null, live: false })).toMatch(/^Holding on your design\. Turn Live on/);
  });

  it("moves on only with Live on, while searching, to a known body that is not on screen", () => {
    const p = { live: true, shown: 0, info: { status: "running" as const, training: 2 }, known: [0, 1, 2] };
    expect(bodyToFollow(p)).toBe(2);
    expect(bodyToFollow({ ...p, live: false })).toBeNull();
    expect(bodyToFollow({ ...p, shown: 2 })).toBeNull();
    expect(bodyToFollow({ ...p, info: { status: "stopped", training: 2 } })).toBeNull();
    expect(bodyToFollow({ ...p, info: { status: "running", training: null } })).toBeNull();
    expect(bodyToFollow({ ...p, known: [0, 1] })).toBeNull();
    expect(bodyToFollow({ ...p, info: { status: "paused", training: 2 } })).toBe(2);
    expect(bodyToFollow({ ...p, info: null })).toBeNull();
  });
});
