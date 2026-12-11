import { beforeEach, describe, expect, it } from "vitest";
import type { CourseSpec, RobotSpec } from "../api/types";
import {
  RANDOM_TERRAIN,
  SELECTIONS_KEY,
  loadSelections,
  readSelections,
  reconcileSelections,
  reconcileWithLibrary,
  resolveCourseId,
  resolveRobotId,
  setRaceBrain,
  setRaceCourse,
  setRaceRobot,
  setTrainBrain,
  setTrainRobot,
  useSelections,
} from "./selections";

class MemStorage {
  m = new Map<string, string>();
  getItem(k: string) {
    return this.m.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.m.set(k, v);
  }
  removeItem(k: string) {
    this.m.delete(k);
  }
}

const robot = (id: string) => ({ id, name: id }) as unknown as RobotSpec;
const course = (id: string) => ({ id, name: id }) as unknown as CourseSpec;
const robots = ["rover", "dog", "walker"].map(robot);
const courses = ["flat-run", "rolling-hills", "ledges"].map(course);

let store: MemStorage;
beforeEach(() => {
  store = new MemStorage();
  (globalThis as { localStorage?: unknown }).localStorage = store;
  loadSelections();
});

describe("each tab has its own choices", () => {
  it("picking a robot in Train does not change Race, and the other way round", () => {
    setTrainRobot("dog");
    setRaceRobot("walker");
    expect(useSelections.getState().train.robotId).toBe("dog");
    expect(useSelections.getState().race.robotId).toBe("walker");
    setTrainRobot("rover");
    expect(useSelections.getState().race.robotId).toBe("walker");
    setRaceCourse("ledges");
    setRaceBrain("b1");
    expect(useSelections.getState().train).toEqual({ robotId: "rover", brainId: null });
  });

  it("a new robot goes back to its default brain", () => {
    setTrainRobot("dog");
    setTrainBrain("old-brain");
    setTrainRobot("dog"); // the same robot keeps its brain
    expect(useSelections.getState().train.brainId).toBe("old-brain");
    setTrainRobot("rover");
    expect(useSelections.getState().train.brainId).toBeNull();
  });
});

describe("the choices are remembered", () => {
  it("across a reload", () => {
    setTrainRobot("dog");
    setTrainBrain("b7");
    setRaceRobot("walker");
    setRaceCourse(RANDOM_TERRAIN);
    expect(store.getItem(SELECTIONS_KEY)).not.toBeNull();
    useSelections.setState({ train: { robotId: null, brainId: null }, race: { robotId: null, brainId: null, courseId: null } });
    loadSelections();
    expect(useSelections.getState().train).toEqual({ robotId: "dog", brainId: "b7" });
    expect(useSelections.getState().race).toEqual({ robotId: "walker", brainId: null, courseId: RANDOM_TERRAIN });
  });

  it("anything unreadable counts as nothing chosen", () => {
    store.setItem(SELECTIONS_KEY, "{not json");
    expect(readSelections().train.robotId).toBeNull();
    store.setItem(SELECTIONS_KEY, JSON.stringify({ train: { robotId: 3 } }));
    expect(readSelections().train.robotId).toBeNull();
  });
});

describe("a deleted robot or course falls back", () => {
  it("to Rover, else the first robot; to Rolling hills, else the first course", () => {
    expect(resolveRobotId("dog", robots)).toBe("dog");
    expect(resolveRobotId("gone", robots)).toBe("rover");
    expect(resolveRobotId(null, [robot("dog"), robot("walker")])).toBe("dog");
    expect(resolveRobotId("x", [])).toBeNull();
    expect(resolveCourseId("ledges", courses)).toBe("ledges");
    expect(resolveCourseId("gone", courses)).toBe("rolling-hills");
    expect(resolveCourseId(RANDOM_TERRAIN, courses)).toBe(RANDOM_TERRAIN);
    expect(resolveCourseId(null, [])).toBe(RANDOM_TERRAIN);
  });

  it("only in the tab that chose it, dropping the brain chosen for it", () => {
    const s = {
      train: { robotId: "dog", brainId: "dog-brain" },
      race: { robotId: "walker", brainId: "walker-brain", courseId: "ledges" },
    };
    expect(reconcileSelections(s, robots, courses)).toBe(s);
    const next = reconcileSelections(s, [robot("rover"), robot("walker")], courses);
    expect(next.train).toEqual({ robotId: "rover", brainId: null });
    expect(next.race).toEqual(s.race);
    const noLedges = reconcileSelections(s, robots, [course("flat-run")]);
    expect(noLedges.race.courseId).toBe("flat-run");
    expect(noLedges.race.brainId).toBe("walker-brain");
  });

  it("and the fallback is remembered", () => {
    setTrainRobot("dog");
    reconcileWithLibrary([robot("walker")], courses);
    expect(useSelections.getState().train.robotId).toBe("walker");
    loadSelections();
    expect(useSelections.getState().train.robotId).toBe("walker");
  });
});
