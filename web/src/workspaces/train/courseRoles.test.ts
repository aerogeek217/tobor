import { describe, expect, it } from "vitest";
import type { CourseScore, EpisodeResult, EvalStats, TrainConfig } from "../../api/types";
import { courseRole, FALLBACK_TRAIN_DEFAULTS, fromForm, MAX_TEST_COURSES, roleCounts, setCourseRole, testedCourses, toForm, validateForm, type ConfigForm } from "./configForm";
import { changedConfig, formChanged } from "./settingsChange";
import { savedTestRows } from "./evalModel";

const copy = <T,>(x: T): T => JSON.parse(JSON.stringify(x)) as T;
const lib = [
  { id: "a", name: "A", role: "train" },
  { id: "b", name: "B", role: "test" },
  { id: "c", name: "C", role: "test" },
];
const cfg = (p: Partial<TrainConfig> = {}): TrainConfig => ({ ...copy(FALLBACK_TRAIN_DEFAULTS), ...p });
const roles = (f: ConfigForm, library: ReadonlyArray<{ id: string }> = lib) => library.map((c) => courseRole(f, c.id));

describe("saved course roles: reading a config", () => {
  it("a new run: what the role says is trained on is Training, every other course Test", () => {
    const f = toForm(cfg(), lib);
    expect(roles(f)).toEqual(["training", "test", "test"]);
    expect(f.testCourses).toBeNull();
    expect(roleCounts(f, lib)).toEqual({ training: 1, test: 2, neither: 0 });
  });

  it("the older role-based fallback: nothing from the library when use_library_courses is off", () => {
    expect(roles(toForm(cfg({ use_library_courses: false }), lib))).toEqual(["test", "test", "test"]);
  });

  it("named practice courses win over the role; test_courses null tests every other course", () => {
    expect(roles(toForm(cfg({ practice_courses: ["b"], test_courses: null }), lib))).toEqual(["test", "training", "test"]);
  });

  it("a test list: named courses are Test, the rest Neither; a practised id in the list stays Training", () => {
    const f = toForm(cfg({ practice_courses: ["a"], test_courses: ["a", "c"] }), lib);
    expect(roles(f)).toEqual(["training", "neither", "test"]);
    expect(f.testCourses).toEqual(["c"]);
  });

  it("a test list that leaves nothing out reads as null", () => {
    expect(toForm(cfg({ practice_courses: ["a"], test_courses: ["b", "c"] }), lib).testCourses).toBeNull();
  });

  it("a course saved after the run started: Test with no list, Neither with one", () => {
    const later = [...lib, { id: "d", name: "D", role: "test" }];
    expect(courseRole(toForm(cfg({ practice_courses: ["a"], test_courses: null }), later), "d")).toBe("test");
    expect(courseRole(toForm(cfg({ practice_courses: ["a"], test_courses: ["b"] }), later), "d")).toBe("neither");
  });

  it("a course deleted from the library stays named, and does not count as Neither", () => {
    const f = toForm(cfg({ practice_courses: ["a", "gone"], test_courses: ["b", "c", "gone2"] }), lib);
    expect(f.practiceCourses).toEqual(["a", "gone"]);
    // Every course still in the library is Training or Test: the list reads as null.
    expect(f.testCourses).toBeNull();
    const g = toForm(cfg({ practice_courses: ["a"], test_courses: ["b", "gone2"] }), lib);
    expect(g.testCourses).toEqual(["b", "gone2"]);
    expect(fromForm(g, FALLBACK_TRAIN_DEFAULTS).test_courses).toEqual(["b", "gone2"]);
  });
});

describe("saved course roles: choosing and writing", () => {
  it("without a Neither the config says null, so courses saved later are tested", () => {
    const f = toForm(cfg(), lib);
    const c = fromForm(f, FALLBACK_TRAIN_DEFAULTS);
    expect(c.practice_courses).toEqual(["a"]);
    expect(c.test_courses).toBeNull();
    // Test → Training → Test: still null.
    const g = setCourseRole(setCourseRole(f, "b", "training", lib), "b", "test", lib);
    expect(g.testCourses).toBeNull();
    expect(fromForm(g, FALLBACK_TRAIN_DEFAULTS).practice_courses).toEqual(["a"]);
  });

  it("a Neither names the Test courses, in library order", () => {
    const f = setCourseRole(toForm(cfg(), lib), "b", "neither", lib);
    expect(roles(f)).toEqual(["training", "neither", "test"]);
    const c = fromForm(f, FALLBACK_TRAIN_DEFAULTS);
    expect(c.practice_courses).toEqual(["a"]);
    expect(c.test_courses).toEqual(["c"]);
    // Training to Neither as well; then nothing is tested but the generated courses.
    const g = setCourseRole(setCourseRole(f, "a", "neither", lib), "c", "neither", lib);
    expect(roles(g)).toEqual(["neither", "neither", "neither"]);
    expect(fromForm(g, FALLBACK_TRAIN_DEFAULTS)).toMatchObject({ practice_courses: [], use_library_courses: false, test_courses: [] });
  });

  it("back to no Neither: null again", () => {
    const f = setCourseRole(toForm(cfg(), lib), "b", "neither", lib);
    expect(setCourseRole(f, "b", "test", lib).testCourses).toBeNull();
    expect(setCourseRole(f, "b", "training", lib)).toMatchObject({ practiceCourses: ["a", "b"], testCourses: null });
  });

  it("Training keeps the library's order and a deleted id", () => {
    const f = toForm(cfg({ practice_courses: ["c", "gone"] }), lib);
    expect(setCourseRole(f, "a", "training", lib).practiceCourses).toEqual(["a", "c", "gone"]);
  });

  it("round-trips a config with a list", () => {
    const c = cfg({ practice_courses: ["a"], test_courses: ["c"], use_library_courses: true });
    expect(fromForm(toForm(c, lib), FALLBACK_TRAIN_DEFAULTS)).toEqual(c);
  });
});

describe("saved course roles: validation", () => {
  it("nothing to train on is said with training, not practise", () => {
    const f = { ...toForm(cfg(), lib), generatedTerrain: false, practiceCourses: [] };
    const p = validateForm(f).find((x) => x.field === "practice")!;
    expect(p.message).toMatch(/train/i);
    expect(p.message).not.toMatch(/practi[cs]e/i);
  });

  it("at most 256 named test courses, as the server", () => {
    const f = toForm(cfg(), lib);
    const ids = (n: number) => Array.from({ length: n }, (_, i) => `t${i}`);
    expect(validateForm({ ...f, testCourses: ids(MAX_TEST_COURSES) }).map((p) => p.field)).not.toContain("test.max");
    expect(validateForm({ ...f, testCourses: ids(MAX_TEST_COURSES + 1) }).map((p) => p.field)).toContain("test.max");
    expect(validateForm({ ...f, testCourses: null }).map((p) => p.field)).not.toContain("test.max");
  });
});

describe("saved course roles: changing the settings", () => {
  it("a change of role is a change, and the config sent carries the new test_courses", () => {
    const old = cfg({ practice_courses: ["a"], test_courses: null, learner: copy(FALLBACK_TRAIN_DEFAULTS.learner) });
    const opened = toForm(old, lib);
    expect(formChanged(opened, toForm(old, lib))).toBe(false);
    const now = setCourseRole(opened, "c", "neither", lib);
    expect(formChanged(opened, now)).toBe(true);
    expect(changedConfig(now, old).test_courses).toEqual(["b"]);
    // Changed back: nothing to send.
    expect(formChanged(opened, setCourseRole(now, "c", "test", lib))).toBe(false);
    // Unchanged, the settings in force are sent as they are.
    expect(changedConfig(opened, old).test_courses).toBeNull();
  });
});

describe("Lab's saved test courses", () => {
  const result = { end: "reached", reached: true, secs: 9, progress: 1 } as EpisodeResult;
  const score = (id: string | null, name: string): CourseScore => ({ course_id: id, name, difficulty: null, result, tries: 1, finished: 1 });
  const ev = (tests: CourseScore[]): EvalStats => ({ run_id: "r", generation: 10, validation: { n: 32, completion: 0.5, progress: 0.5, tries: 1, always: 0, ever: 0 }, validation_trained: { n: 4, completion: 0.5, progress: 0.5, tries: 1, always: 0, ever: 0 }, validation_bins: [], practice_courses: [], test: null, test_courses: tests, body: null, benchmark: null });

  it("leaves out a course set to Neither, and waits for a score only for the tested ones", () => {
    const c = cfg({ practice_courses: ["a"], test_courses: ["c"] });
    expect(testedCourses(c, lib).map((x) => x.id)).toEqual(["c"]);
    expect(savedTestRows(c, lib, null)).toEqual([{ key: "c", id: "c", name: "C", score: null }]);
    // An evaluation from before "b" was set to Neither still scored it: it is not listed.
    const rows = savedTestRows(c, lib, ev([score("b", "B"), score("c", "C")]));
    expect(rows.map((r) => [r.id, r.score !== null])).toEqual([["c", true]]);
  });

  it("with no list, every course not trained on, the older runs' way", () => {
    expect(savedTestRows(cfg(), lib, null).map((r) => r.id)).toEqual(["b", "c"]);
  });

  it("keeps the score of a course deleted from the library", () => {
    const rows = savedTestRows(cfg(), lib, ev([score("gone", "Gone"), score(null, "Old")]));
    expect(rows.map((r) => r.key)).toEqual(["b", "c", "gone", "#1"]);
    expect(rows[3].id).toBeNull();
  });
});
