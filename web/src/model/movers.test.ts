import { describe, expect, it } from "vitest";
import type { CourseSpec, MovingPart, PartShape, Vec2 } from "../api/types";
import * as M from "./movers";
import { validateCourse, issueMover } from "./validate";
import { emptyCourse, courseBoundsWithMovers, courseBounds } from "./course";
import { dist } from "./geometry";

// The course of crates/model/tests/contract.rs (`course_with_movers`).
const bar = (x0: number, x1: number, y: number): PartShape => ({ type: "capsule", a: { x: x0, y }, b: { x: x1, y }, radius: 0.05 });
function contractCourse(): CourseSpec {
  return {
    id: "movers",
    name: "Movers",
    terrain: [{ points: [{ x: -5, y: 0 }, { x: 30, y: 0 }] }],
    start: { x: 0, y: 0 },
    goal: { x: 25, y: 0 },
    goal_radius: 0.5,
    role: "test",
    movers: [
      { id: 1, shape: bar(4, 6, 1), friction: 1, motion: { type: "slide", travel: { x: 3, y: 0.5 }, period: 6 } },
      { id: 2, shape: bar(10, 12, 1), friction: 1, motion: { type: "turn", pivot: { x: 11, y: 1 }, speed: 0.5 } },
      { id: 3, shape: bar(14, 18, 0.6), friction: 1, motion: { type: "hinge", pivot: { x: 16, y: 0.6 }, density: 100, limits: { min: -0.2, max: 0.4 }, damping: 5 } },
      { id: 4, shape: { type: "circle", center: { x: 20, y: 0.3 }, radius: 0.25 }, friction: 0.8, motion: { type: "loose", density: 50 } },
    ],
  };
}

const close = (a: number, b: number, eps = 1e-5) => expect(Math.abs(a - b)).toBeLessThan(eps);

describe("scheduled motion (contract: scheduled_motion_is_a_function_of_time)", () => {
  const c = contractCourse();
  it("slides by travel × (1 − cos(2πt/period)) / 2", () => {
    const slide = c.movers[0];
    expect(M.scheduledTransform(slide, 0)).toEqual([0, 0, 0]);
    const [x, y, a] = M.scheduledTransform(slide, 3)!; // half a period: fully travelled
    close(x, 3);
    close(y, 0.5);
    expect(a).toBe(0);
    const back = M.scheduledTransform(slide, 6)!;
    close(back[0], 0, 1e-4);
    close(back[1], 0, 1e-4);
    const q = M.scheduledTransform(slide, 1.5)!; // a quarter: half way
    close(q[0], 1.5);
  });
  it("turns about its pivot at a steady speed, the pivot staying put", () => {
    const turn = c.movers[1];
    expect(M.scheduledTransform(turn, 0)).toEqual([0, 0, 0]);
    const tf = M.scheduledTransform(turn, 2)!;
    close(tf[2], 1, 1e-6);
    const pivot: Vec2 = { x: 11, y: 1 };
    expect(dist(M.applyTf(tf, pivot), pivot)).toBeLessThan(1e-4);
    // The far end has gone round by 1 rad.
    const end = M.applyTf(tf, { x: 12, y: 1 });
    close(end.x, 11 + Math.cos(1));
    close(end.y, 1 + Math.sin(1));
  });
  it("leaves hinged and loose parts to the simulation", () => {
    expect(M.scheduledTransform(c.movers[2], 1)).toBeNull();
    expect(M.scheduledTransform(c.movers[3], 1)).toBeNull();
    expect(M.isScheduled(c.movers[0].motion)).toBe(true);
    expect(M.isScheduled(c.movers[3].motion)).toBe(false);
    const pose = M.scheduledPose(c.movers, 3);
    expect(Array.from(pose.slice(6))).toEqual([0, 0, 0, 0, 0, 0]);
    close(pose[0], 3);
  });
});

describe("mirroring (contract: moving_parts_validate_mirror_and_round_trip)", () => {
  const c = contractCourse();
  it("flips what must flip", () => {
    const m = c.movers.map(M.mirroredMover);
    expect(m[0].motion).toEqual({ type: "slide", travel: { x: -3, y: 0.5 }, period: 6 });
    expect(m[1].motion).toEqual({ type: "turn", pivot: { x: -11, y: 1 }, speed: -0.5 });
    const h = m[2].motion;
    expect(h.type === "hinge" && h.limits).toEqual({ min: -0.4, max: 0.2 });
    expect(m.map(M.mirroredMover)).toEqual(c.movers);
  });
  it("draws a mirrored run's parts where they are in the authored course", () => {
    // A leftward course runs mirrored: the simulator moves the reflected part
    // with the reflected motion. Reflecting the result back must equal the
    // authored part moved by the authored motion.
    for (const part of [c.movers[0], c.movers[1]]) {
      for (const t of [0.7, 2.1, 4.4]) {
        const simTf = M.scheduledTransform(M.mirroredMover(part), t)!;
        const drawn = M.moverShapeAt(part, simTf, true);
        const expected = M.moverShapeAt(part, M.scheduledTransform(part, t)!, false);
        if (drawn.type !== "capsule" || expected.type !== "capsule") throw new Error("bar expected");
        expect(dist(drawn.a, expected.a)).toBeLessThan(1e-4);
        expect(dist(drawn.b, expected.b)).toBeLessThan(1e-4);
      }
    }
    // Concretely: half way through, the platform is 3 m to the right and 0.5 up.
    const half = M.moverShapeAt(c.movers[0], [-3, 0.5, 0], true);
    expect(half).toEqual({ type: "capsule", a: { x: 7, y: 1.5 }, b: { x: 9, y: 1.5 }, radius: 0.05 });
    // Not mirrored: the transform applies as it is.
    expect(M.moverShapeAt(c.movers[0], [3, 0.5, 0], false)).toEqual(half);
    // No transform: as placed.
    expect(M.moverShapeAt(c.movers[3], null, true)).toBe(c.movers[3].shape);
  });
  it("mirrors a rotation the right way round", () => {
    // A ball rolled by +0.5 rad in the mirrored run turns by −0.5 rad as authored.
    const ball: MovingPart = { id: 9, shape: { type: "circle", center: { x: 2, y: 0 }, radius: 1 }, friction: 1, motion: { type: "loose", density: 10 } };
    const s = M.moverShapeAt(ball, [1, 0, 0], true);
    expect(s.type === "circle" && s.center).toEqual({ x: 1, y: 0 });
  });
});

describe("reach and bounds", () => {
  it("holds the part wherever it can go; plain bounds ignore parts", () => {
    const c = contractCourse();
    const slide = M.moverReach(c.movers[0]);
    close(slide.maxX, 9.05);
    close(slide.maxY, 1.55);
    const turn = M.moverReach(c.movers[1]);
    close(turn.minY, 1 - 1.05);
    close(turn.maxY, 1 + 1.05);
    expect(courseBounds(c).maxY).toBe(0);
    expect(courseBoundsWithMovers(c).maxY).toBeGreaterThan(1);
  });
});

describe("validation (contract: bad_moving_parts_are_rejected)", () => {
  const errors = (f: (c: CourseSpec) => void) => {
    const c = contractCourse();
    f(c);
    return validateCourse(c).filter((i) => i.severity === "error");
  };
  it("accepts a sensible course with one of each motion", () => {
    expect(validateCourse(contractCourse())).toEqual([]);
  });
  it("rejects what validate.rs rejects, naming the part", () => {
    expect(errors((c) => (c.movers[1].id = 1)).length).toBeGreaterThan(0);
    const fr = errors((c) => (c.movers[0].friction = -1));
    expect(fr.map((i) => i.message)).toEqual(["Moving part 1: friction must be between 0 and 4."]);
    expect(issueMover(fr[0])).toBe(1);
    expect(errors((c) => (c.movers[0].motion = { type: "slide", travel: { x: 3, y: 0 }, period: 0.1 }))[0].message).toBe(
      "Moving part 1: the time there and back must be between 0.5 and 120 s.",
    );
    expect(errors((c) => (c.movers[0].motion = { type: "slide", travel: { x: 300, y: 0 }, period: 1 }))[0].message).toBe("Moving part 1: it travels too fast (at most 20 m/s).");
    expect(errors((c) => (c.movers[1].motion = { type: "turn", pivot: { x: 11, y: 1 }, speed: 99 }))[0].message).toBe("Moving part 2: it may turn at most 10 rad/s either way.");
    expect(errors((c) => (c.movers[3].motion = { type: "loose", density: 0 })).length).toBeGreaterThan(0);
    expect(errors((c) => (c.movers[2].motion = { type: "hinge", pivot: { x: 16, y: 0.6 }, density: 100, limits: { min: 0.1, max: 0.4 }, damping: 5 })).length).toBe(1);
    expect(errors((c) => (c.movers[2].motion = { type: "hinge", pivot: { x: 16, y: 0.6 }, density: 100, limits: null, damping: -1 }))[0].message).toBe("Moving part 3: damping must be 0 or more.");
    expect(errors((c) => (c.movers[0].shape = bar(1999, 1999.5, 1))).map((i) => i.message)).toEqual(["Moving part 1: where it travels to is out of range."]);
    expect(
      errors((c) => {
        const m = c.movers[3];
        c.movers = Array.from({ length: 17 }, (_, i) => ({ ...m, id: i }));
      }).some((i) => i.message === "Too many moving parts (max 16)."),
    ).toBe(true);
  });
  it("reads the part from a server issue's message", () => {
    expect(issueMover({ severity: "error", target: { type: "course" }, message: "Moving part 12: its pivot is out of range." })).toBe(12);
    expect(issueMover({ severity: "error", target: { type: "course" }, message: "Duplicate moving part id 3." })).toBe(3);
    expect(issueMover({ severity: "error", target: { type: "course" }, message: "The course has no terrain." })).toBeNull();
  });
  it("treats a course saved before moving parts as having none", () => {
    const old = { ...emptyCourse("x", "x") } as Partial<CourseSpec>;
    delete old.movers;
    expect(validateCourse(old as CourseSpec)).toEqual([]);
    expect(M.withMovers(old as CourseSpec).movers).toEqual([]);
  });
});

describe("editing operations", () => {
  const base = () => ({ ...emptyCourse("c", "c") });
  it("adds parts with fresh ids and sensible, valid settings", () => {
    let c = base();
    for (const kind of M.MOTION_KINDS) {
      for (const shape of ["capsule", "circle"] as const) {
        c = M.addMover(c, M.newMover(M.nextMoverId(c), kind, shape, { x: 5, y: 1 }, 0));
      }
    }
    expect(c.movers.map((m) => m.id)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(validateCourse(c)).toEqual([]);
    // A loose part is set down on the ground below the click.
    const ball = c.movers.find((m) => m.motion.type === "loose" && m.shape.type === "circle")!;
    expect(ball.shape.type === "circle" && ball.shape.center.y).toBeCloseTo(0.02 + 0.25 + 0.005, 6);
  });
  it("moves, reshapes, retargets and deletes without touching the input", () => {
    const c0 = M.addMover(base(), M.newMover(1, "turn", "capsule", { x: 2, y: 1 }));
    const frozen = JSON.stringify(c0);
    const moved = M.translateMovers(c0, [1], { x: 1, y: -0.5 });
    const m = moved.movers[0];
    expect(m.shape.type === "capsule" && m.shape.a).toEqual({ x: 2, y: 0.5 });
    expect(m.motion.type === "turn" && m.motion.pivot).toEqual({ x: 3, y: 0.5 }); // the pivot moves with it
    const reshaped = M.updateMover(c0, 1, (x) => M.dragMoverHandle(x, "b", { x: 4, y: 2 }, { x: 0, y: 0 }));
    expect(reshaped.movers[0].shape.type === "capsule" && reshaped.movers[0].shape.b).toEqual({ x: 4, y: 2 });
    const pivoted = M.updateMover(c0, 1, (x) => M.dragMoverHandle(x, "pivot", { x: 1, y: 1 }, { x: 0, y: 0 }));
    expect(pivoted.movers[0].motion.type === "turn" && pivoted.movers[0].motion.pivot).toEqual({ x: 1, y: 1 });
    expect(M.deleteMovers(c0, [1]).movers).toEqual([]);
    expect(M.deleteMovers(c0, [99])).toBe(c0);
    expect(JSON.stringify(c0)).toBe(frozen);
  });
  it("sets where a platform travels to from its handle", () => {
    const c0 = M.addMover(base(), M.newMover(1, "slide", "capsule", { x: 2, y: 1 }));
    const m = M.dragMoverHandle(c0.movers[0], "travel", { x: 6, y: 2 }, { x: 0, y: 0 });
    expect(m.motion).toEqual({ type: "slide", travel: { x: 4, y: 1 }, period: 6 });
    const h = M.moverHandles(m).find((x) => x.handle === "travel")!;
    expect(h.at).toEqual({ x: 6, y: 2 });
  });
  it("duplicates with new ids, offset", () => {
    let c = M.addMover(base(), M.newMover(1, "hinge", "capsule", { x: 2, y: 1 }));
    c = M.addMover(c, M.newMover(2, "loose", "circle", { x: 4, y: 1 }));
    const { course, ids } = M.duplicateMovers(c, [1, 2]);
    expect(ids).toEqual([3, 4]);
    expect(course.movers).toHaveLength(4);
    const copy = course.movers[2];
    expect(copy.motion.type === "hinge" && copy.motion.pivot).toEqual({ x: 2.5, y: 1.5 });
    expect(validateCourse(course)).toEqual([]);
  });
  it("switches motion and shape, keeping what carries over", () => {
    const m = M.newMover(1, "hinge", "capsule", { x: 2, y: 1 });
    const hinge = { ...m, motion: { ...m.motion, density: 321, pivot: { x: 1.5, y: 1 } } as typeof m.motion };
    const loose = M.withMotionKind(hinge, "loose");
    expect(loose.motion).toEqual({ type: "loose", density: 321 });
    const turn = M.withMotionKind(hinge, "turn");
    expect(turn.motion.type === "turn" && turn.motion.pivot).toEqual({ x: 1.5, y: 1 });
    const ball = M.withShapeKind(m, "circle");
    expect(ball.shape.type).toBe("circle");
    expect(M.withShapeKind(ball, "capsule").shape.type).toBe("capsule");
  });
  it("finds the part under a point", () => {
    const c = M.addMover(base(), M.newMover(1, "slide", "capsule", { x: 2, y: 1 }));
    expect(M.moverAt(c, { x: 2.3, y: 1.02 })?.id).toBe(1);
    expect(M.moverAt(c, { x: 2.3, y: 1.2 })).toBeNull();
    expect(M.moverAt(c, { x: 2.3, y: 1.2 }, 0.2)?.id).toBe(1);
  });
  it("reports the top speed of a platform", () => {
    close(M.slidePeakSpeed({ type: "slide", travel: { x: 3, y: 4 }, period: Math.PI }), 5);
  });
});
