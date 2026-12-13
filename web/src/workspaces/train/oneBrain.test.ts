import { describe, expect, it } from "vitest";
import type { RobotSpec, RunSummary, SearchInfo } from "../../api/types";
import { brainFacts, brainOf, changedBodyQuestion, deleteQuestion, discardQuestion, evolveTargets, evolveTip, noSearchWhy, resetOffered, resetQuestion, searchCanStartFrom, searchOf, startsFromText, switchOpensSettings, trainingOf, trainMode, trainMoreStep, whatItHas } from "./oneBrain";
import { sameBody, uniqueName } from "../../model/robot";

const run = (p: Partial<RunSummary>): RunSummary => ({
  id: "x",
  robot_id: "rover",
  robot_name: "Rover",
  status: "stopped",
  generation: 10,
  created_at: 1,
  elapsed_secs: 1,
  difficulty: 0,
  last_checkpoint: 10,
  validation_completion: 0.5,
  test_completion: null,
  champion_completion: 1,
  robot_current: true,
  tunes_body: false,
  search: null,
  benchmark: null,
  settings_changes: 0,
  learner: "reinforcement",
  ...p,
});

const info = (p: Partial<SearchInfo>): SearchInfo => ({
  id: "s",
  robot_id: "rover",
  robot_name: "Rover",
  status: "stopped",
  created_at: 1,
  learner: "reinforcement",
  round: 3,
  training: null,
  bodies: 9,
  living: 6,
  best: 0,
  best_completion: null,
  design_completion: null,
  courses: 32,
  robot_current: true,
  stop_at_round: null,
  evolving: true,
  ...p,
});

describe("a robot's brain", () => {
  it("is its ordinary run, or body 0's run of its search; changed bodies and other robots' brains are not", () => {
    const own = run({ id: "own" });
    const body0 = run({ id: "body0", search: { search: "s", body: 0 } });
    const body3 = run({ id: "body3", search: { search: "s", body: 3 }, created_at: 9, benchmark: 0.9 });
    const dog = run({ id: "dog", robot_id: "dog", benchmark: 0.9 });
    expect(brainOf("rover", [body3, dog, own])?.id).toBe("own");
    // With a search the starting design's run is the brain: a robot with a search always has one.
    expect(brainOf("rover", [body3, dog, body0])?.id).toBe("body0");
    expect(brainOf("rover", [body3, dog])).toBeNull();
    expect(brainOf("rover", [])).toBeNull();
  });

  it("with more than one (an older server): the one training, then the best score, then the most generations, then the newest", () => {
    const low = run({ id: "low", benchmark: 0.2, created_at: 5 });
    const high = run({ id: "high", benchmark: 0.6, created_at: 1 });
    const unmeasured = run({ id: "unmeasured", generation: 900, created_at: 9 });
    const training = run({ id: "training", status: "paused", created_at: 0 });
    expect(brainOf("rover", [low, high, unmeasured])?.id).toBe("high");
    expect(brainOf("rover", [low, high, unmeasured, training])?.id).toBe("training");
    expect(brainOf("rover", [unmeasured, run({ id: "few", generation: 5, created_at: 99 })])?.id).toBe("unmeasured");
    expect(brainOf("rover", [run({ id: "a", created_at: 1 }), run({ id: "b", created_at: 2 })])?.id).toBe("b");
    expect(brainOf("rover", [run({ id: "nan", benchmark: Number.NaN, generation: 1 }), run({ id: "g", generation: 2 })])?.id).toBe("g");
  });
});

describe("a robot's body search", () => {
  it("is the one for the robot, else none", () => {
    expect(searchOf("rover", [info({ id: "dog", robot_id: "dog" }), info({ id: "mine" })])?.id).toBe("mine");
    expect(searchOf("rover", [info({ robot_id: "dog" })])).toBeNull();
  });
  it("with more than one: the one running, then the most rounds, then the newest", () => {
    const many = info({ id: "many", round: 9 });
    const newer = info({ id: "newer", round: 3, created_at: 5 });
    const older = info({ id: "older", round: 3, created_at: 2 });
    const running = info({ id: "running", round: 0, status: "running" });
    expect(searchOf("rover", [older, many, newer])?.id).toBe("many");
    expect(searchOf("rover", [older, newer])?.id).toBe("newer");
    expect(searchOf("rover", [many, running, older])?.id).toBe("running");
  });
});

describe("the robot's training", () => {
  const brain = run({ id: "b", status: "stopped" });
  const body0 = run({ id: "s-body0", search: { search: "s", body: 0 }, status: "running" });

  it("is its brain without a search: its state, and train more once it has a saved brain", () => {
    const t = trainingOf("rover", [brain], [], undefined);
    expect(t.search).toBeNull();
    expect(t.brain?.id).toBe("b");
    expect(t.status).toBe("stopped");
    expect(t.resumable).toBe(true);
    expect(trainingOf("rover", [run({ last_checkpoint: null })], [], undefined).resumable).toBe(false);
    expect(trainingOf("rover", [run({ status: "paused" })], [], undefined).status).toBe("paused");
  });

  it("is its search when it has one: the search's state, whatever body 0's run says", () => {
    const t = trainingOf("rover", [body0], [info({ status: "paused" })], undefined);
    expect(t.search?.id).toBe("s");
    expect(t.brain?.id).toBe("s-body0");
    expect(t.status).toBe("paused");
    expect(trainingOf("rover", [run({ id: "s-body0", search: { search: "s", body: 0 }, last_checkpoint: null })], [info({ status: "stopped" })], undefined).resumable).toBe(true);
  });

  it("names what else trains, which train more stops first", () => {
    const dogRun = run({ id: "d", robot_id: "dog", robot_name: "Dog", status: "running" });
    expect(trainingOf("rover", [brain, dogRun], [], dogRun).blocker).toBe("Dog's brain");
    // Its own brain is not something else.
    expect(trainingOf("rover", [run({ id: "b", status: "running" })], [], run({ id: "b", status: "running" })).blocker).toBeNull();
    const dogSearch = info({ id: "ds", robot_id: "dog", robot_name: "Dog", status: "running" });
    expect(trainingOf("rover", [brain], [dogSearch], undefined).blocker).toBe("Dog's evolution");
    expect(trainingOf("rover", [body0], [info({ status: "running" })], undefined).blocker).toBeNull();
  });

  it("offers Reset brain while nothing trains; with a search while the search is stopped", () => {
    expect(resetOffered({ brain, search: null })).toBe(true);
    expect(resetOffered({ brain: run({ status: "running" }), search: null })).toBe(false);
    expect(resetOffered({ brain: null, search: null })).toBe(false);
    expect(resetOffered({ brain: body0, search: info({ status: "stopped" }) })).toBe(true);
    expect(resetOffered({ brain: body0, search: info({ status: "paused" }) })).toBe(false);
    expect(resetOffered({ brain: body0, search: info({ status: "running" }) })).toBe(false);
  });
});

describe("the same body", () => {
  const rover = {
    id: "rover",
    name: "Rover",
    core: 0,
    parts: [{ id: 0, shape: { type: "box", w: 1, h: 0.4 }, density: 1, friction: 0.8, fragile: false, mirror: null }],
    joints: [],
    sensors: [],
  } as unknown as RobotSpec;
  const copy = () => JSON.parse(JSON.stringify(rover)) as RobotSpec;

  it("ignores the name, the order of fields and missing or empty optional fields", () => {
    expect(sameBody(rover, { ...copy(), name: "Rover two" })).toBe(true);
    const reordered = JSON.parse(`{"sensors":[],"joints":[],"parts":${JSON.stringify(rover.parts)},"core":0,"name":"x","id":"rover"}`) as RobotSpec;
    expect(sameBody(rover, reordered)).toBe(true);
    const noMirror = copy();
    delete (noMirror.parts[0] as unknown as Record<string, unknown>).mirror;
    expect(sameBody(rover, noMirror)).toBe(true);
  });

  it("sees any other change", () => {
    const moved = copy();
    moved.parts[0].density = 1.01;
    expect(sameBody(rover, moved)).toBe(false);
    expect(sameBody(rover, { ...copy(), core: 1 })).toBe(false);
    expect(sameBody(rover, { ...copy(), id: "other" })).toBe(false);
    expect(sameBody(rover, { ...copy(), parts: [] })).toBe(false);
  });
});

describe("a name not taken", () => {
  it("is the name itself, else the next number", () => {
    expect(uniqueName("Rover", ["Dog"])).toBe("Rover");
    expect(uniqueName("Rover", ["Rover", "rover 2"])).toBe("Rover 3");
  });
});

describe("the questions before something goes", () => {
  it("name the robot, the generations and the score when measured", () => {
    expect(brainFacts(1, null)).toBe("1 generation");
    expect(brainFacts(120, 0.5)).toBe("120 generations, 16.0 of 32 on the standard test");
    const r = resetQuestion("Rover", { generation: 120, benchmark: null });
    expect(r.title).toBe("Reset Rover's brain?");
    expect(r.lines!.join(" ")).toContain("120 generations");
    expect(r.lines!.join(" ")).toContain("cannot be undone");
    expect(r.lines).toEqual(["Its brain is deleted: 120 generations.", "This cannot be undone."]);
  });

  it("with a body search, Reset says the brain and the search are both deleted", () => {
    const r = resetQuestion("Rover", { generation: 1650, benchmark: 0.25 }, true);
    expect(r.title).toBe("Reset Rover's brain?");
    expect(r.lines).toEqual(["Its brain and its body search are both deleted. The brain: 1650 generations, 8.0 of 32 on the standard test.", "Robots saved from the search stay. This cannot be undone."]);
  });

  it("the search settings say where a search from the brain starts: its newest saved state", () => {
    expect(startsFromText({ generation: 1500, last_checkpoint: 1500 })).toBe("Starts from its brain: 1500 generations");
    expect(startsFromText({ generation: 1503, last_checkpoint: 1500 })).toBe("Starts from its brain: 1500 generations");
    expect(startsFromText({ generation: 1, last_checkpoint: null })).toBe("Starts from its brain: 1 generation");
  });

  it("Discard says how many changed bodies go and that the robot keeps its brain with its generations", () => {
    const d = discardQuestion("Rover", 8, 1650);
    expect(d.title).toBe("Discard Rover's body search?");
    expect(d.lines).toEqual(["8 changed bodies go with their brains.", "Rover keeps its brain, with its 1650 generations. Robots saved from the search stay.", "This cannot be undone."]);
    expect(discardQuestion("Rover", 1, 1).lines!.slice(0, 2)).toEqual(["1 changed body goes with its brain.", "Rover keeps its brain, with its 1 generation. Robots saved from the search stay."]);
    expect(discardQuestion("Rover", 0, 0).lines![0]).toBe("No changed body goes.");
  });

  it("say what goes with a robot", () => {
    expect(whatItHas(false, false)).toBeNull();
    expect(whatItHas(true, true)).toBe("its brain and its body search");
    expect(changedBodyQuestion("Rover", "its brain and its body search", "Rover 2").lines).toEqual(["Save as a new robot: “Rover 2”. Rover keeps its brain and its body search.", "Save and reset: its brain and its body search are deleted."]);
    expect(changedBodyQuestion("Rover", "its brain", "Rover 2").choices.map((c) => c.label)).toEqual(["Save as a new robot", "Save and reset"]);
    expect(deleteQuestion("Rover", "its brain").lines![0]).toBe("It goes from the library with its brain.");
  });

  it("use no dashes as punctuation and never say adopt", () => {
    const qs = [
      resetQuestion("Rover", { generation: 3, benchmark: 0.1 }),
      resetQuestion("Rover", { generation: 3, benchmark: null }, true),
      discardQuestion("Rover", 1, 3),
      changedBodyQuestion("Rover", "its body search", "Rover 2"),
      deleteQuestion("Rover", null),
    ];
    for (const q of qs) for (const s of [q.title, ...(q.lines ?? []), ...q.choices.map((c) => c.label)]) {
      expect(s).not.toMatch(/[–—]| - /);
      expect(s).not.toMatch(/adopt|your /i);
    }
  });
});

describe("the Body search switch", () => {
  const brain = run({ id: "b" });

  it("makes Train start a body search while on, and train the brain while off", () => {
    expect(trainMode(true)).toBe("search");
    expect(trainMode(false)).toBe("train");
  });

  it("makes Train ask the search's settings for a brain without a search while on, else resume it", () => {
    expect(trainMoreStep({ brain, search: null }, true)).toBe("settings");
    expect(trainMoreStep({ brain, search: null }, false)).toBe("resume");
    // A brain that tunes its body cannot start a search: it resumes whatever the switch says.
    const tuning = run({ id: "t", tunes_body: true });
    expect(searchCanStartFrom(tuning)).toBe(false);
    expect(searchCanStartFrom(brain)).toBe(true);
    expect(trainMoreStep({ brain: tuning, search: null }, true)).toBe("resume");
  });

  it("makes Train tell a search the switch first when it differs", () => {
    expect(trainMoreStep({ brain, search: info({ evolving: true }) }, true)).toBe("resume");
    expect(trainMoreStep({ brain, search: info({ evolving: true }) }, false)).toBe("evolve-and-resume");
    expect(trainMoreStep({ brain, search: info({ evolving: false }) }, true)).toBe("evolve-and-resume");
    expect(trainMoreStep({ brain, search: info({ evolving: false }) }, false)).toBe("resume");
  });

  it("is told to the robot's search in any state, and to the one training elsewhere", () => {
    const own = info({ id: "own" });
    const other = info({ id: "other", robot_id: "dog", status: "paused" });
    expect(evolveTargets(own, [own, other])).toEqual(["own", "other"]);
    expect(evolveTargets(null, [own, other])).toEqual(["other"]);
    expect(evolveTargets(own, [own, info({ id: "idle", robot_id: "dog" })])).toEqual(["own"]);
    const running = info({ id: "own", status: "running" });
    expect(evolveTargets(running, [running])).toEqual(["own"]);
    expect(evolveTargets(null, [])).toEqual([]);
  });

  it("asks the search's settings at once only when turned on while the robot's brain without a search trains", () => {
    expect(switchOpensSettings(true, { brain: run({ status: "running" }), search: null })).toBe(true);
    expect(switchOpensSettings(true, { brain: run({ status: "paused" }), search: null })).toBe(true);
    expect(switchOpensSettings(true, { brain, search: null })).toBe(false);
    expect(switchOpensSettings(false, { brain: run({ status: "running" }), search: null })).toBe(false);
    expect(switchOpensSettings(true, { brain: run({ status: "running" }), search: info({}) })).toBe(false);
    expect(switchOpensSettings(true, { brain: null, search: null })).toBe(false);
    expect(switchOpensSettings(true, { brain: run({ status: "running", tunes_body: true }), search: null })).toBe(false);
  });

  it("says why not for a brain no body search can start from, and nothing otherwise", () => {
    const tuning = run({ id: "t", tunes_body: true });
    expect(noSearchWhy({ brain: tuning, search: null })).toBe("Not with this brain: it tunes its body's proportions. Reset brain, then Train starts a body search.");
    expect(noSearchWhy({ brain: run({ id: "t", tunes_body: true, status: "running" }), search: null })).not.toBeNull();
    expect(noSearchWhy({ brain, search: null })).toBeNull();
    expect(noSearchWhy({ brain: null, search: null })).toBeNull();
    // A robot that has a search has it, whatever its brain's record says.
    expect(noSearchWhy({ brain: tuning, search: info({}) })).toBeNull();
    expect(noSearchWhy({ brain: tuning, search: null })).not.toMatch(/[–—]| - |\bstop/i);
  });

  it("says its state and what a click does, without dashes", () => {
    expect(evolveTip(true)).toBe("Body search is on: training also tries changed bodies, each with its own brain, and keeps the better ones. Click to keep the bodies as they are.");
    expect(evolveTip(false)).toBe("Body search is off: training changes no body. Click to try changed bodies as well.");
    for (const on of [true, false]) expect(evolveTip(on)).not.toMatch(/[–—]| - /);
  });
});
