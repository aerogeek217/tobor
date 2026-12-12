import { beforeEach, describe, expect, it } from "vitest";
import type { CourseSpec, RobotSpec } from "../api/types";
import {
  RANDOM_TERRAIN,
  SELECTIONS_KEY,
  currentSelections,
  loadSelections,
  parseSelections,
  readSelections,
  reconcileSelections,
  reconcileWithLibrary,
  resolveCourseId,
  resolveRobotId,
  setCourse,
  setRobot,
  setSide,
  shownSide,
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

describe("one set of choices", () => {
  it("a new robot keeps the course", () => {
    setRobot("dog");
    setCourse("ledges");
    setRobot("rover");
    expect(currentSelections()).toEqual({ robotId: "rover", sides: {}, courseId: "ledges" });
  });

  it("each robot keeps the side it was shown on", () => {
    setRobot("dog");
    setSide("dog", "search");
    setRobot("rover");
    setSide("rover", "brain");
    setRobot("dog");
    expect(useSelections.getState().sides).toEqual({ dog: "search", rover: "brain" });
  });
});

describe("the side shown", () => {
  it("is the brain without a search, whatever was remembered", () => {
    expect(shownSide(undefined, true, false)).toBe("brain");
    expect(shownSide("search", true, false)).toBe("brain");
    expect(shownSide("search", false, false)).toBe("brain");
  });
  it("is the remembered one when the robot has a search", () => {
    expect(shownSide("search", true, true)).toBe("search");
    expect(shownSide("brain", false, true)).toBe("brain");
  });
  it("is the search for a robot with a search and no brain yet, else the brain", () => {
    expect(shownSide(undefined, false, true)).toBe("search");
    expect(shownSide(undefined, true, true)).toBe("brain");
  });
});

describe("the choices are remembered", () => {
  it("across a reload", () => {
    setRobot("dog");
    setSide("dog", "search");
    setCourse(RANDOM_TERRAIN);
    expect(store.getItem(SELECTIONS_KEY)).not.toBeNull();
    useSelections.setState({ robotId: null, sides: {}, courseId: null });
    loadSelections();
    expect(currentSelections()).toEqual({ robotId: "dog", sides: { dog: "search" }, courseId: RANDOM_TERRAIN });
  });

  it("anything unreadable counts as nothing chosen", () => {
    store.setItem(SELECTIONS_KEY, "{not json");
    expect(readSelections().robotId).toBeNull();
    store.setItem(SELECTIONS_KEY, JSON.stringify({ robotId: 3, courseId: ["x"], sides: { dog: "both", rover: "search" } }));
    expect(readSelections()).toEqual({ robotId: null, sides: { rover: "search" }, courseId: null });
    expect(parseSelections("null")).toEqual({ robotId: null, sides: {}, courseId: null });
  });

  it("a chosen brain from before is dropped: a robot's brain is its one brain", () => {
    expect(parseSelections(JSON.stringify({ robotId: "dog", brainId: "dog-brain", courseId: "ledges" }))).toEqual({ robotId: "dog", sides: {}, courseId: "ledges" });
  });

  it("the old Train and Race choices carry over: Train's robot, Race's course", () => {
    store.setItem(
      SELECTIONS_KEY,
      JSON.stringify({
        train: { robotId: "dog", brainId: "dog-brain" },
        race: { robotId: "walker", brainId: "walker-brain", courseId: "ledges" },
      }),
    );
    loadSelections();
    expect(currentSelections()).toEqual({ robotId: "dog", sides: {}, courseId: "ledges" });
    // Written back in the new shape on the next choice.
    setCourse("flat-run");
    expect(JSON.parse(store.getItem(SELECTIONS_KEY)!)).toEqual({ robotId: "dog", sides: {}, courseId: "flat-run" });
  });

  it("an old value with only one tab carries over what it has", () => {
    expect(parseSelections(JSON.stringify({ race: { robotId: "walker", courseId: RANDOM_TERRAIN } }))).toEqual({ robotId: null, sides: {}, courseId: RANDOM_TERRAIN });
    expect(parseSelections(JSON.stringify({ train: { robotId: "walker", brainId: "b" } }))).toEqual({ robotId: "walker", sides: {}, courseId: null });
  });
});

describe("fallbacks", () => {
  it("robot: Rover, else the first", () => {
    expect(resolveRobotId("dog", robots)).toBe("dog");
    expect(resolveRobotId("gone", robots)).toBe("rover");
    expect(resolveRobotId(null, [robot("dog"), robot("walker")])).toBe("dog");
    expect(resolveRobotId("x", [])).toBeNull();
  });

  it("course: the brain's first practised saved course, else the first saved course, else random terrain", () => {
    expect(resolveCourseId("ledges", courses, ["flat-run"])).toBe("ledges");
    expect(resolveCourseId(null, courses, ["gone", "ledges", "flat-run"])).toBe("ledges");
    expect(resolveCourseId("gone", courses, ["rolling-hills"])).toBe("rolling-hills");
    expect(resolveCourseId(null, courses)).toBe("flat-run");
    expect(resolveCourseId(null, courses, ["gone"])).toBe("flat-run");
    expect(resolveCourseId(RANDOM_TERRAIN, courses)).toBe(RANDOM_TERRAIN);
    expect(resolveCourseId(null, [])).toBe(RANDOM_TERRAIN);
  });

  it("a deleted robot falls back and its side is forgotten; a deleted course is forgotten", () => {
    const s = { robotId: "dog", sides: { dog: "search" as const }, courseId: "ledges" };
    expect(reconcileSelections(s, robots, courses)).toBe(s);
    expect(reconcileSelections(s, [robot("rover"), robot("walker")], courses)).toEqual({ robotId: "rover", sides: {}, courseId: "ledges" });
    expect(reconcileSelections(s, robots, [course("flat-run")])).toEqual({ robotId: "dog", sides: { dog: "search" }, courseId: null });
    const random = { ...s, courseId: RANDOM_TERRAIN };
    expect(reconcileSelections(random, robots, [])).toBe(random);
  });

  it("and the fallback is remembered", () => {
    setRobot("dog");
    reconcileWithLibrary([robot("walker")], courses);
    expect(useSelections.getState().robotId).toBe("walker");
    loadSelections();
    expect(useSelections.getState().robotId).toBe("walker");
  });
});
