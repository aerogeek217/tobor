import { describe, expect, it } from "vitest";
import type { BodySearchSummary, BodyVariant, RunSummary, SearchInfo, SetScore, VariantScore } from "../../api/types";
import {
  FALLBACK_SEARCH_DEFAULTS,
  activeSearch,
  familyTree,
  firstReplacementRound,
  bodyName,
  bodyNameLower,
  bodyToFollow,
  changeWords,
  changesSentence,
  changesShort,
  copySearch,
  isProportionsOnly,
  isBrainRun,
  lineage,
  proportionsOnly,
  roundBegan,
  roundEnd,
  roundProgress,
  bodyChipName,
  pickerBodies,
  protectedFor,
  roundSeries,
  roundStep,
  roundText,
  searchSetSize,
  stopAtText,
  validateSearch,
  inSearch,
  madeFrom,
  nextParents,
  nextParentsText,
  revertOffer,
  revertQuestion,
  revertTip,
  revertedText,
  KEEP_BODIES_STEP,
} from "./searchModel";
import { defaultBrain, robotTraining, sessionsFor } from "./robotStatus";
import { brainOf } from "./oneBrain";
import { activeRun } from "./trainStore";
import { parseRounds } from "./SearchForm";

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
  settings_changes: 0,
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
  evolving: true,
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
  removed: false,
  restored: null,
  generations: 0,
  stats: { mass: 18, width: 1, height: 0.6, power: 4000, change: 0 },
  parts: 9,
  joints: 8,
  sensors: 4,
  scores: [],
  ...p,
});

describe("runs that belong to a body search", () => {
  const body0 = run({ id: "s1-body0", created_at: 5, search: { search: "s1", body: 0 } });
  const body3 = run({ id: "s1-body3", created_at: 6, status: "running", search: { search: "s1", body: 3 }, robot_current: false });
  const runs = [body0, body3];

  it("body 0's run is the robot's brain; a changed body's run is not", () => {
    expect(isBrainRun(body0)).toBe(true);
    expect(isBrainRun(body3)).toBe(false);
    expect(isBrainRun(run({ search: null }))).toBe(true);
    expect(sessionsFor("dog", runs).map((r) => r.id)).toEqual(["s1-body0"]);
    expect(defaultBrain("dog", runs)?.id).toBe("s1-body0");
    expect(brainOf("dog", runs)?.id).toBe("s1-body0");
    // A changed body in training does not make the robot's brain "training now"; body 0 in training does.
    expect(robotTraining("dog", runs).kind).toBe("trained");
    expect(robotTraining("dog", [{ ...body0, status: "running" }, body3]).kind).toBe("training");
    expect(robotTraining("dog", [body3]).kind).toBe("untrained");
    // The search is the one thing training: no body's run is an ordinary run that trains.
    expect(activeRun([{ ...body0, status: "running" }, body3])).toBeUndefined();
  });
});

describe("searches", () => {
  it("finds the active one", () => {
    const list = [info({ id: "a", created_at: 1 }), info({ id: "b", created_at: 3, robot_id: "walker" }), info({ id: "c", created_at: 2, status: "paused" })];
    expect(activeSearch(list)?.id).toBe("c");
    expect(activeSearch([info({})])).toBeUndefined();
  });

  it("says where a search stands", () => {
    expect(roundText(info({ status: "running", round: 2 }))).toBe("round 3");
    expect(roundText(info({ round: 1 }))).toBe("1 round done");
    expect(roundText(info({ round: 0 }))).toBe("no round finished yet");
    expect(stopAtText(info({}))).toBeNull();
    expect(stopAtText(info({ status: "running", round: 2, stop_at_round: 10 }))).toBe("stops after round 10");
    expect(stopAtText(info({ round: 10, stop_at_round: 10 }))).toBe("stopped by itself after round 10");
    expect(stopAtText(info({ round: 4, stop_at_round: 10 }))).toBe("would stop after round 10");
  });
});

describe("rounds and the bodies", () => {
  const summary: BodySearchSummary = {
    config: FALLBACK_SEARCH_DEFAULTS,
    round: 2,
    best: 2,
    start_generation: 0,
    round_end: 0,
    evolving: true,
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

  it("lays the family tree out by who came from whom, the living lines only", () => {
    const t = familyTree(summary.variants, { all: false });
    const at = (id: number) => t.nodes.find((n) => n.id === id)!;
    // Body 1 is retired and nothing living came from it: left out, and counted on the starting design.
    expect(t.nodes.map((n) => n.id)).toEqual([0, 2, 3, 4, 5]);
    expect(at(0)).toEqual({ id: 0, parent: null, depth: 0, row: 1.25, hidden: 1 });
    // Bodies 3 and 4 were made from body 2: one column on, under each other in the order they were made.
    expect(at(2)).toEqual({ id: 2, parent: 0, depth: 1, row: 0.5, hidden: 0 });
    expect(at(3)).toMatchObject({ parent: 2, depth: 2, row: 0 });
    expect(at(4)).toMatchObject({ parent: 2, depth: 2, row: 1 });
    expect(at(5)).toMatchObject({ parent: 0, depth: 1, row: 2 });
    expect(t.rows).toBe(3);
    expect(t.columns).toBe(3);
    // No two bodies in one place.
    for (const a of t.nodes) for (const b of t.nodes) if (a.id < b.id) expect(a.depth !== b.depth || a.row !== b.row).toBe(true);
  });

  it("draws the retired lines too when asked, or the one on screen", () => {
    const all = familyTree(summary.variants, { all: true });
    expect(all.nodes.map((n) => n.id)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(all.nodes.every((n) => n.hidden === 0)).toBe(true);
    expect(all.nodes.find((n) => n.id === 1)).toMatchObject({ depth: 1, row: 0 });
    expect(all.nodes.find((n) => n.id === 0)).toMatchObject({ row: 1.5 });
    expect(all.rows).toBe(4);
    // A retired body on screen is drawn with its line, whatever the switch says.
    const kept = familyTree(summary.variants, { all: false, keep: 1 });
    expect(kept.nodes.map((n) => n.id)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(kept.nodes.find((n) => n.id === 0)!.hidden).toBe(0);
  });

  it("keeps a long search as low as its living lines", () => {
    // Three bodies at a time; every round the newest but one is retired and a copy of the design takes its place.
    const many: Array<Pick<BodyVariant, "id" | "parent" | "born" | "retired">> = [
      { id: 0, parent: null, born: 0, retired: null },
      { id: 1, parent: 0, born: 0, retired: 1 },
      { id: 2, parent: 0, born: 0, retired: null },
    ];
    for (let r = 1; r <= 40; r++) many.push({ id: r + 2, parent: 0, born: r, retired: r < 40 ? r + 1 : null });
    const t = familyTree(many, { all: false });
    expect(t.nodes.map((n) => n.id)).toEqual([0, 2, 42]);
    expect(t.rows).toBe(2);
    expect(t.nodes[0].hidden).toBe(40);
    expect(familyTree(many, { all: true }).rows).toBe(42);
  });

  it("counts a whole retired line on the body it hangs from, and draws a body without a known parent as a root", () => {
    const line: Array<Pick<BodyVariant, "id" | "parent" | "born" | "retired">> = [
      { id: 0, parent: null, born: 0, retired: null },
      { id: 1, parent: 0, born: 0, retired: 3 },
      { id: 2, parent: 1, born: 1, retired: 4 },
      { id: 3, parent: 0, born: 3, retired: null },
      { id: 4, parent: 3, born: 4, retired: 5 },
    ];
    const t = familyTree(line, { all: false });
    expect(t.nodes.map((n) => [n.id, n.hidden])).toEqual([[0, 2], [3, 1]]);
    const lost = familyTree([...line, { id: 9, parent: 77, born: 2, retired: null }], { all: false });
    expect(lost.nodes.find((n) => n.id === 9)).toMatchObject({ parent: null, depth: 0 });
    expect(lost.rows).toBe(2);
  });

  it("says when the first new bodies can come", () => {
    const start = { config: FALLBACK_SEARCH_DEFAULTS, round: 0, variants: [variant({}), variant({ id: 1, parent: 0 }), variant({ id: 2, parent: 0 })] };
    // Safe for two comparisons: the comparison of round 3 is the first that can retire one.
    expect(firstReplacementRound(start)).toBe(3);
    expect(firstReplacementRound({ ...start, round: 2 })).toBe(3);
    expect(firstReplacementRound({ ...start, round: 3 })).toBeNull();
    expect(firstReplacementRound({ ...start, config: { ...FALLBACK_SEARCH_DEFAULTS, grace: 0 } })).toBe(1);
    // Once the tree shows a change there is nothing to announce.
    expect(firstReplacementRound(summary)).toBeNull();
  });

  it("names body 0 as where the search started, never as the user's", () => {
    expect(bodyName(0)).toBe("Starting design");
    expect(bodyNameLower(0)).toBe("the starting design");
    expect(bodyName(5)).toBe("Body 5");
    expect(bodyNameLower(5)).toBe("body 5");
  });

  it("says how far a body is through the round", () => {
    // Round 3 of a search with 50 generations per round: every body starts it at generation 100 and trains to 150.
    expect(roundProgress(100, 100, 150)).toBe(0);
    expect(roundProgress(125, 100, 150)).toBe(0.5);
    expect(roundProgress(150, 100, 150)).toBe(1);
    // Never outside 0..1, and nothing without a generation or a round of no length.
    expect(roundProgress(90, 100, 150)).toBe(0);
    expect(roundProgress(175, 100, 150)).toBe(1);
    expect(roundProgress(null, 100, 150)).toBeNull();
    expect(roundProgress(10, 0, 0)).toBeNull();
  });

  it("finds where the round in progress began and where it ends", () => {
    const base = { config: { ...FALLBACK_SEARCH_DEFAULTS, stage_generations: 50 }, start_generation: 0, round_end: 0 };
    // Before the first comparison: from the brain's age when the search began.
    expect(roundBegan({ ...base, round: 0, start_generation: 1500, round_end: 1550, variants: [variant({ id: 0 })] })).toBe(1500);
    // After one: the training age of the latest comparison.
    const two = [variant({ id: 0, scores: [score(1, 0.4, 1, 1550), score(2, 0.5, 1, 1600)] }), variant({ id: 3, scores: [score(2, 0.3, 2, 1600)] })];
    expect(roundBegan({ ...base, round: 2, start_generation: 1500, round_end: 1650, variants: two })).toBe(1600);
    // The round in progress keeps its length when the setting changes: round_end says where it ends.
    expect(roundEnd({ ...base, round: 2, start_generation: 1500, round_end: 1650, config: { ...base.config, stage_generations: 80 } })).toBe(1650);
    // Data from before round_end (0): start + (round + 1) × stage.
    expect(roundEnd({ ...base, round: 2, start_generation: 1500 })).toBe(1650);
    expect(roundEnd({ ...base, round: 0 })).toBe(50);
    // No comparison of the latest round kept (bodies removed): from where it ends, back one length.
    expect(roundBegan({ ...base, round: 2, round_end: 150, variants: [variant({ id: 0 })] })).toBe(100);
  });

  it("names a body on Play's chip: the robot's name for the starting design", () => {
    expect(bodyChipName(0, "Dog")).toBe("Dog");
    expect(bodyChipName(5, "Dog")).toBe("Body 5");
  });

  it("lists the living bodies for Play's picker in rank order, marking the best and the one training", () => {
    const summary = {
      round: 3,
      best: 4,
      variants: [
        variant({ id: 0, scores: [score(2, 0.5, 1), score(3, 0.5, 2)] }),
        variant({ id: 1, parent: 0, retired: 2, scores: [score(1, 0.2, 3), score(2, 0.1, 4)] }),
        variant({ id: 2, parent: 0, removed: true, retired: 3, scores: [score(3, 0.9, 1)] }),
        variant({ id: 4, parent: 0, scores: [score(3, 0.6, 1)] }),
        variant({ id: 5, parent: 4, born: 3 }),
        // Reverted to: compared last in round 1.
        variant({ id: 6, parent: 0, restored: 3, scores: [score(1, 0.3, 2)] }),
        variant({ id: 7, parent: 0, scores: [score(3, 0.2, 3)] }),
      ],
    };
    const rows = pickerBodies(summary, 7);
    expect(rows.map((r) => r.id)).toEqual([4, 0, 7, 6, 5]);
    expect(rows.map((r) => r.rank)).toEqual([1, 2, 3, null, null]);
    expect(rows.find((r) => r.best)?.id).toBe(4);
    expect(rows.filter((r) => r.training).map((r) => r.id)).toEqual([7]);
    expect(rows.find((r) => r.id === 5)?.completion).toBeNull();
    expect(rows.find((r) => r.id === 6)?.completion).toBeCloseTo(0.3);
    // No best before the first comparison.
    expect(pickerBodies({ ...summary, round: 0, best: 0, variants: [variant({ id: 0 }), variant({ id: 1, parent: 0 })] }, null).map((r) => [r.id, r.best])).toEqual([
      [0, false],
      [1, false],
    ]);
  });

  it("knows a body's line and its protection", () => {
    expect(lineage(summary.variants, 4)).toEqual([0, 2, 4]);
    expect(protectedFor(summary.variants[3], 2)).toBe(1);
    expect(protectedFor(summary.variants[4], 2)).toBe(2);
    expect(protectedFor(summary.variants[0], 2)).toBe(0);
    expect(protectedFor(summary.variants[1], 5)).toBe(0);
  });

  it("finds the bodies made from a body, directly and through others", () => {
    expect(madeFrom(summary.variants, 2)).toEqual([3, 4]);
    expect(madeFrom(summary.variants, 0)).toEqual([1, 2, 3, 4, 5]);
    expect(madeFrom(summary.variants, 4)).toEqual([]);
    // In any order, and without the removed ones.
    expect(madeFrom([...summary.variants].reverse(), 2)).toEqual([3, 4]);
    expect(madeFrom(summary.variants.map((v) => (v.id === 3 ? { ...v, removed: true } : v)), 2)).toEqual([4]);
  });

  it("offers Revert for a retired body or one with bodies made from it, usable only once the search is stopped", () => {
    const vs = summary.variants;
    expect(revertOffer(vs[2], vs, "stopped")).toEqual({ shown: true, why: null });
    expect(revertOffer(vs[0], vs, "stopped")).toEqual({ shown: true, why: null });
    // Retired, nothing made from it: it can live again.
    expect(revertOffer(vs[1], vs, "stopped")).toEqual({ shown: true, why: null });
    // Running or paused: shown, not usable, and the tooltip says to stop first.
    expect(revertOffer(vs[2], vs, "running")).toEqual({ shown: true, why: "Stop the body search first: then it can revert to body 2." });
    expect(revertOffer(vs[1], vs, "paused").why).toMatch(/^Stop the body search first/);
    // A living body with nothing made from it: nothing to take back, no button.
    expect(revertOffer(vs[4], vs, "stopped").shown).toBe(false);
    expect(revertOffer(vs[4], vs, "running").shown).toBe(false);
    // Bodies made from it that were removed do not count.
    const gone = vs.map((v) => (v.id === 3 || v.id === 4 ? { ...v, removed: true } : v));
    expect(revertOffer(gone[2], gone, "stopped").shown).toBe(false);
    expect(revertOffer(gone[3], gone, "stopped").shown).toBe(false);
  });

  it("asks before reverting: names the body, the bodies deleted, a retired body's brain, and that it cannot be undone", () => {
    const vs = summary.variants;
    // Two bodies made from it, named; it lives, so nothing about living again.
    expect(revertQuestion(vs[2], vs)).toEqual({
      title: "Revert to Body 2?",
      lines: ["The 2 bodies made from it are deleted with their brains: Body 3 and Body 4.", "The next new bodies are made from it. This cannot be undone."],
      choices: [{ key: "revert", label: "Revert", tone: "danger" }],
    });
    // Retired with nothing made from it: it lives again.
    expect(revertQuestion(vs[1], vs).lines).toEqual(["Body 1 lives again with the brain it had when it was retired in round 2.", "The next new bodies are made from it. This cannot be undone."]);
    // The starting design, with five bodies made from it: still named.
    const d = revertQuestion(vs[0], vs);
    expect(d.title).toBe("Revert to the starting design?");
    expect(d.lines![0]).toBe("The 5 bodies made from it are deleted with their brains: Body 1, Body 2, Body 3, Body 4 and Body 5.");
    // One body: named in the singular; retired, so it lives again.
    const one = [variant({}), variant({ id: 1, parent: 0, retired: 6 }), variant({ id: 2, parent: 1, born: 3, retired: 5 })];
    expect(revertQuestion(one[1], one).lines).toEqual([
      "Body 2, made from it, is deleted with its brain.",
      "Body 1 lives again with the brain it had when it was retired in round 6.",
      "The next new bodies are made from it. This cannot be undone.",
    ]);
    // Many: only counted.
    const many = [variant({}), ...Array.from({ length: 8 }, (_, i) => variant({ id: i + 1, parent: i }))];
    expect(revertQuestion(many[1], many).lines![0]).toBe("The 7 bodies made from it are deleted with their brains.");
  });

  it("uses no dashes and never says adopt in what Revert shows", () => {
    const vs = summary.variants;
    const texts = [
      ...[vs[0], vs[1], vs[2]].flatMap((v) => {
        const q = revertQuestion(v, vs);
        return [q.title, ...(q.lines ?? []), ...q.choices.map((c) => c.label), revertTip(v, vs), revertOffer(v, vs, "running").why ?? ""];
      }),
      nextParentsText({ round: 2, variants: [variant({}), variant({ id: 6, parent: 0, restored: 2 })] })!.short,
      nextParentsText({ round: 2, variants: [variant({}), variant({ id: 6, parent: 0, restored: 2 })] })!.tip,
      revertedText({ restored: 4 })!,
    ];
    for (const s of texts) {
      expect(s).not.toMatch(/[–—]| - /);
      expect(s).not.toMatch(/adopt|your /i);
    }
  });

  it("says what Revert does in its tooltip", () => {
    const vs = summary.variants;
    expect(revertTip(vs[2], vs)).toBe("Take the search back to body 2. The 2 bodies made from it are deleted with their brains. The next new bodies are made from it.");
    expect(revertTip(vs[1], vs)).toBe("Take the search back to body 1. It lives again with the brain it had when it was retired. The next new bodies are made from it.");
  });
});

describe("a search reverted to a body", () => {
  // Reverted to body 2 after round 3: bodies 3 and 4, made from it, are removed. Body 3 was the best of rounds 2 and 3.
  const summary: BodySearchSummary = {
    config: FALLBACK_SEARCH_DEFAULTS,
    round: 3,
    best: 2,
    start_generation: 0,
    round_end: 0,
    evolving: true,
    variants: [
      variant({ id: 0, scores: [score(1, 0.5, 2), score(2, 0.5, 3), score(3, 0.5, 3)] }),
      variant({ id: 1, parent: 0, retired: 2, scores: [score(1, 0.3, 3), score(2, 0.2, 4)] }),
      variant({ id: 2, parent: 0, restored: 3, scores: [score(1, 0.6, 1), score(2, 0.55, 2), score(3, 0.6, 2)] }),
      variant({ id: 3, parent: 2, born: 1, removed: true, retired: 3, scores: [score(2, 0.7, 1), score(3, 0.8, 1)] }),
      variant({ id: 4, parent: 3, born: 2, removed: true, retired: 3, scores: [score(3, 0.4, 4)] }),
      variant({ id: 5, parent: 0, born: 2, scores: [score(3, 0.3, 5)] }),
    ],
  };

  it("leaves the removed bodies out of the tree, drawn or counted", () => {
    expect(inSearch(summary.variants).map((v) => v.id)).toEqual([0, 1, 2, 5]);
    const t = familyTree(summary.variants, { all: false });
    expect(t.nodes.map((n) => n.id)).toEqual([0, 2, 5]);
    // "+1" on the design is body 1; the removed bodies are not counted anywhere.
    expect(t.nodes.map((n) => n.hidden)).toEqual([1, 0, 0]);
    expect(familyTree(summary.variants, { all: true }).nodes.map((n) => n.id)).toEqual([0, 1, 2, 5]);
    // Even asked to keep a removed body, it is not drawn.
    expect(familyTree(summary.variants, { all: false, keep: 3 }).nodes.map((n) => n.id)).toEqual([0, 2, 5]);
  });

  it("charts the best body still in the search, round by round", () => {
    const s = roundSeries(summary);
    expect(s.map((p) => p.best)).toEqual([2, 2, 2]);
    expect(s[2].bestCourses).toBeCloseTo(19.2);
  });

  it("protects the body reverted to as a new body, counting only its later comparisons", () => {
    const v = summary.variants[2];
    expect(protectedFor(v, 2)).toBe(2);
    expect(protectedFor({ ...v, scores: [...v.scores, score(4, 0.6, 1)] }, 2)).toBe(1);
    expect(protectedFor({ ...v, scores: [...v.scores, score(4, 0.6, 1), score(5, 0.6, 1)] }, 2)).toBe(0);
    expect(protectedFor({ ...v, restored: null }, 2)).toBe(0);
    // With no protection set, it still gets through its first comparison (its changed copy is made then).
    expect(protectedFor(v, 0)).toBe(1);
    expect(protectedFor({ ...v, scores: [...v.scores, score(4, 0.6, 1)] }, 0)).toBe(0);
  });

  it("says where the next new bodies come from until the next round is done", () => {
    expect(nextParents(summary)).toEqual([2]);
    expect(nextParentsText(summary)).toEqual({
      short: "next from body 2",
      tip: "The search was reverted to body 2: the next round makes at least one changed copy of it, and no new body from any other. After that, round by round, the weaker half is retired and changed copies of the better bodies take their places, as usual.",
    });
    expect(nextParents({ ...summary, round: 4 })).toEqual([]);
    expect(nextParentsText({ ...summary, round: 4 })).toBeNull();
    // Two bodies reverted to since the last round, the design one of them.
    const two = summary.variants.map((v) => (v.id === 0 ? { ...v, restored: 3 } : v));
    expect(nextParentsText({ round: 3, variants: two })!.short).toBe("next from the starting design and body 2");
    expect(revertedText(summary.variants[2])).toBe("The search was reverted to it after round 3.");
    expect(revertedText({ restored: 0 })).toBe("The search was reverted to it before the first round was done.");
    expect(revertedText(summary.variants[5])).toBeNull();
  });

  it("while Body search is off for the search, says no new bodies are made and announces none", () => {
    expect(nextParents({ ...summary, evolving: false })).toEqual([]);
    expect(nextParentsText({ ...summary, evolving: false })).toBeNull();
    const q = revertQuestion(summary.variants[1], summary.variants, false);
    expect(q.lines!.at(-1)).toBe("No new bodies are made while Body search is off. This cannot be undone.");
    expect(revertQuestion(summary.variants[1], summary.variants).lines!.at(-1)).toBe("The next new bodies are made from it. This cannot be undone.");
    for (const t of [KEEP_BODIES_STEP.short, KEEP_BODIES_STEP.tip, ...q.lines!]) expect(t).not.toMatch(/[\u2013\u2014]| - /);
    expect(KEEP_BODIES_STEP.short).toBe("off: bodies stay as they are");
  });

  it("does not count removed bodies when announcing the first replacements", () => {
    // Reverted to the design before any round: the bodies it began with are all removed, none retired, none made later.
    const back = {
      config: FALLBACK_SEARCH_DEFAULTS,
      round: 0,
      variants: [variant({ restored: 0 }), variant({ id: 1, parent: 0, removed: true, retired: 0 }), variant({ id: 2, parent: 0 })],
    };
    expect(firstReplacementRound(back)).toBe(3);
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
    expect(changesSentence([])).toBe("The design the search started from.");
    expect(changesSentence([{ type: "remove", part: 6 }])).toBe("Removed part 6 with its hinge and its sensors.");
    expect(changesShort([])).toBe("unchanged");
    expect(changesShort([{ type: "grow", part: 9, onto: 3, joint: 8 }, { type: "grow", part: 10, onto: 5, joint: 9 }])).toBe("new bone, a pair");
    expect(changesShort([{ type: "resize", part: 3, length: 0.8, radius: 1 }])).toBe("part 3 shorter");
  });

  it("uses no dashes as punctuation in what it shows", () => {
    const all = [
      changesSentence([{ type: "split", part: 2, new_part: 11, joint: 10 }, { type: "copy_limb", from: 4, part: 12 }]),
      changesSentence([]),
      bodyName(0),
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


  it("reads the rounds field: empty means until stopped", () => {
    expect(parseRounds("")).toBeNull();
    expect(parseRounds("  ")).toBeNull();
    expect(parseRounds("4")).toBe(4);
  });
});

describe("Live in a search", () => {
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

describe("the step a round is at", () => {
  it("is training while a body trains, comparing while the search runs and none does", () => {
    expect(roundStep({ status: "running" }, 3)).toBe("train");
    expect(roundStep({ status: "running" }, 0)).toBe("train");
    expect(roundStep({ status: "running" }, null)).toBe("compare");
  });

  it("is where it was paused, and nowhere once stopped", () => {
    expect(roundStep({ status: "paused" }, 2)).toBe("train");
    expect(roundStep({ status: "stopped" }, 2)).toBeNull();
    expect(roundStep({ status: "stopped" }, null)).toBeNull();
  });
});
