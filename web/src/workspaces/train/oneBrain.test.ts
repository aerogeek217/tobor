import { describe, expect, it } from "vitest";
import type { RobotSpec, RunSummary, SearchInfo } from "../../api/types";
import { brainFacts, brainOf, changedBodyQuestion, deleteQuestion, discardQuestion, replaceQuestion, resetQuestion, searchOf, whatItHas } from "./oneBrain";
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
  ...p,
});

describe("a robot's brain", () => {
  it("is its one ordinary run; bodies of a search and other robots' brains are not", () => {
    const own = run({ id: "own" });
    const body = run({ id: "body", search: { search: "s", body: 0 }, created_at: 9, benchmark: 0.9 });
    const dog = run({ id: "dog", robot_id: "dog", benchmark: 0.9 });
    expect(brainOf("rover", [body, dog, own])?.id).toBe("own");
    expect(brainOf("rover", [body, dog])).toBeNull();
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
    expect(discardQuestion("Rover", 9).lines![0]).toBe("9 bodies go with their brains. Robots saved from it stay.");
    const rep = replaceQuestion("Rover", { generation: 300, benchmark: 0.25 }, { generation: 200, benchmark: null });
    expect(rep.lines!.slice(0, 2)).toEqual(["Its brain now: 300 generations, 8.0 of 32 on the standard test.", "This brain: 200 generations."]);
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
      discardQuestion("Rover", 1),
      replaceQuestion("Rover", { generation: 3, benchmark: null }, { generation: 4, benchmark: 1 }),
      changedBodyQuestion("Rover", "its body search", "Rover 2"),
      deleteQuestion("Rover", null),
    ];
    for (const q of qs) for (const s of [q.title, ...(q.lines ?? []), ...q.choices.map((c) => c.label)]) {
      expect(s).not.toMatch(/[–—]| - /);
      expect(s).not.toMatch(/adopt|your /i);
    }
  });
});
