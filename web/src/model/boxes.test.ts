import { describe, expect, it } from "vitest";
import type { CourseSpec, MoverShape, MovingPart, Vec2 } from "../api/types";
import * as M from "./movers";
import * as S from "./moverShape";
import { validateCourse, issueMover } from "./validate";
import { emptyCourse } from "./course";
import { dist } from "./geometry";
import { moverPath } from "../render/drawMovers";
import { generateCourse, mirrorCourse, MockMovers } from "../../mock/sim";

// Boxes as moving parts (`MoverShape::Box` in crates/model/src/course.rs).

type Box = S.BoxShape;
const box = (cx: number, cy: number, hx: number, hy: number, angle = 0, radius = 0.02): Box => ({ type: "box", center: { x: cx, y: cy }, half: { x: hx, y: hy }, angle, radius });
const part = (shape: MoverShape, motion: MovingPart["motion"] = { type: "loose", density: 50 }, id = 1): MovingPart => ({ id, shape, friction: 1, motion });
const near = (a: Vec2, b: Vec2, eps = 1e-6) => expect(dist(a, b)).toBeLessThan(eps);
const close = (a: number, b: number, eps = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(eps);

describe("box geometry (MoverShape::corners, bounds, area, farthest_from, mirrored_x)", () => {
  it("has its corners counter-clockwise from (+half.x, +half.y), turned by its angle", () => {
    const c = S.boxCorners(box(1, 2, 2, 1));
    expect(c).toEqual([
      { x: 3, y: 3 },
      { x: -1, y: 3 },
      { x: -1, y: 1 },
      { x: 3, y: 1 },
    ]);
    // A quarter turn: the (+x, +y) corner is now up and to the left.
    const t = S.boxCorners(box(0, 0, 2, 1, Math.PI / 2));
    near(t[0], { x: -1, y: 2 });
    near(t[1], { x: -1, y: -2 });
    near(t[2], { x: 1, y: -2 });
    near(t[3], { x: 1, y: 2 });
    expect(S.moverCorners({ type: "circle", center: { x: 0, y: 0 }, radius: 1 })).toBeNull();
  });
  it("is bounded by its unrounded outline", () => {
    const b = S.moverShapeBounds(box(0, 0, 1, 1, Math.PI / 4, 0.5));
    close(b.maxX, Math.SQRT2);
    close(b.minY, -Math.SQRT2);
    expect(S.moverShapeBounds(box(5, 1, 2, 0.5))).toEqual({ minX: 3, minY: 0.5, maxX: 7, maxY: 1.5 });
  });
  it("measures its area with rounded corners, and its reach from a point", () => {
    close(S.moverShapeArea(box(0, 0, 1, 0.5, 0, 0)), 2);
    close(S.moverShapeArea(box(0, 0, 1, 0.5, 0, 0.5)), 2 - (4 - Math.PI) * 0.25);
    // Fully rounded ends make it a bar: same area as the capsule.
    close(S.moverShapeArea(box(0, 0, 1, 0.5, 0, 0.5)), S.moverShapeArea({ type: "capsule", a: { x: -0.5, y: 0 }, b: { x: 0.5, y: 0 }, radius: 0.5 }));
    close(S.farthestFrom(box(2, 0, 1, 1), { x: 0, y: 0 }), Math.hypot(3, 1));
    close(M.sweepRadius(box(2, 0, 1, 1), { x: 2, y: 0 }), Math.SQRT2);
  });
  it("mirrors across x = 0 with its angle flipped, and back", () => {
    const b = box(3, 1, 1.5, 0.25, 0.4, 0.1);
    const m = S.mirroredMoverShape(b);
    expect(m).toEqual({ type: "box", center: { x: -3, y: 1 }, half: { x: 1.5, y: 0.25 }, angle: -0.4, radius: 0.1 });
    // Its corners are the mirror images of the original's.
    const mc = S.boxCorners(m as Box).map((p) => ({ x: -p.x, y: p.y }));
    for (const p of S.boxCorners(b)) expect(mc.some((q) => dist(p, q) < 1e-6)).toBe(true);
    expect(S.mirroredMoverShape(m)).toEqual(b);
    // A moving part mirrors its box too.
    expect(M.mirroredMover(part(b)).shape).toEqual(m);
  });
  it("is moved by a transform: its centre carried, its angle added", () => {
    const t = S.transformMoverShape(box(1, 0, 0.5, 0.2, 0.1), [0, 0, Math.PI / 2]) as Box;
    near(t.center, { x: 0, y: 1 });
    close(t.angle, 0.1 + Math.PI / 2);
    expect(t.half).toEqual({ x: 0.5, y: 0.2 });
  });
});

describe("hit-testing a box", () => {
  it("measures the signed distance to its rounded, turned outline", () => {
    const b = box(0, 0, 1, 0.5, 0, 0.2);
    close(S.moverShapeDistance(b, { x: 0, y: 0 }), -0.5);
    close(S.moverShapeDistance(b, { x: 2, y: 0 }), 1);
    close(S.moverShapeDistance(b, { x: 0, y: 1 }), 0.5);
    // Past a rounded corner: the distance to the corner's arc, not to the square corner.
    close(S.moverShapeDistance(b, { x: 1, y: 0.5 }), Math.hypot(0.2, 0.2) - 0.2);
    // Turned a quarter: tall instead of wide.
    const t = box(0, 0, 1, 0.1, Math.PI / 2, 0.02);
    expect(S.moverShapeDistance(t, { x: 0, y: 0.9 })).toBeLessThan(0);
    expect(S.moverShapeDistance(t, { x: 0.9, y: 0 })).toBeGreaterThan(0.7);
  });
  it("finds a box under the pointer in the course", () => {
    const c = M.addMover(emptyCourse("c", "c"), part(box(5, 2, 1, 0.1, Math.PI / 4)));
    expect(M.moverAt(c, { x: 5.5, y: 2.5 })?.id).toBe(1); // along its turned length
    expect(M.moverAt(c, { x: 5.5, y: 1.5 })).toBeNull(); // where it would be if level-ish, but it is turned
    expect(M.moversInBox(c, { minX: 5.6, minY: 2.6, maxX: 6, maxY: 3 })).toEqual([1]);
  });
});

describe("resizing and turning a box from its handles", () => {
  const m = part(box(0, 0, 1, 0.5, 0, 0.1));
  const handle = (x: MovingPart, h: M.MoverHandle) => M.moverHandles(x, 0.01).find((e) => e.handle === h)!.at;
  it("shows four corners, four sides and a turning handle above its top side", () => {
    const hs = M.moverHandles(m, 0.01).map((h) => h.handle);
    expect(hs).toEqual(["rotate", "corner0", "corner1", "corner2", "corner3", "side0", "side1", "side2", "side3"]);
    near(handle(m, "side1"), { x: 0, y: 0.5 });
    near(handle(m, "corner2"), { x: -1, y: -0.5 });
    near(handle(m, "rotate"), { x: 0, y: 0.5 + M.ROTATE_HANDLE_PX * 0.01 });
    // A turning part also shows its pivot, first.
    expect(M.moverHandles({ ...m, motion: { type: "turn", pivot: { x: 0, y: 0 }, speed: 1 } })[0].handle).toBe("pivot");
  });
  it("moves one side, the opposite side staying put", () => {
    const r = M.dragMoverHandle(m, "side0", { x: 2, y: 0.3 }, { x: 0, y: 0 }).shape as Box;
    expect(r.half).toEqual({ x: 1.5, y: 0.5 });
    near(r.center, { x: 0.5, y: 0 });
    near(S.boxCorners(r)[1], { x: -1, y: 0.5 }); // the left side has not moved
  });
  it("moves one corner, the opposite corner staying put, also when turned", () => {
    const turned = part(box(0, 0, 1, 0.5, Math.PI / 6, 0.1));
    const fixed = S.boxCorners(turned.shape as Box)[2];
    const target = S.boxToWorld({ x: 0, y: 0 }, Math.PI / 6, { x: 2, y: 1 });
    const r = M.dragMoverHandle(turned, "corner0", target, { x: 0, y: 0 }).shape as Box;
    close(r.angle, Math.PI / 6);
    close(r.half.x, 1.5, 1e-3);
    close(r.half.y, 0.75, 1e-3);
    near(S.boxCorners(r)[2], fixed, 1e-3);
    near(S.boxCorners(r)[0], target, 1e-3);
  });
  it("never turns inside out, and shrinks its rounding to fit", () => {
    const r = M.dragMoverHandle(m, "side1", { x: 0, y: -3 }, { x: 0, y: 0 }).shape as Box;
    expect(r.half.y).toBe(0.01);
    expect(r.radius).toBe(0.01);
    expect(validateCourse(M.addMover(emptyCourse("c", "c"), { ...m, shape: r }))).toEqual([]);
  });
  it("turns about its centre toward the pointer, in steps when asked", () => {
    const r = M.dragMoverHandle(m, "rotate", { x: -1, y: 0 }, { x: 0, y: 0 }).shape as Box;
    close(r.angle, Math.PI / 2, 1e-4);
    near(r.center, { x: 0, y: 0 });
    const stepped = M.dragMoverHandle(m, "rotate", { x: -1, y: 1.1 }, { x: 0, y: 0 }, { angleStep: Math.PI / 12 }).shape as Box;
    close(stepped.angle, Math.PI / 4, 1e-4);
    // The handle is then where the pointer points.
    const h = handle({ ...m, shape: r }, "rotate");
    expect(h.x).toBeLessThan(-0.5);
    close(h.y, 0, 1e-3);
  });
  it("moves with its pivot and duplicates like any part", () => {
    const hinged = part(box(2, 1, 1, 0.1), { type: "hinge", pivot: { x: 2, y: 1 }, density: 100, limits: null, damping: 1 });
    const moved = M.translateMover(hinged, { x: 1, y: -0.5 });
    expect((moved.shape as Box).center).toEqual({ x: 3, y: 0.5 });
    expect(moved.motion.type === "hinge" && moved.motion.pivot).toEqual({ x: 3, y: 0.5 });
    const { course } = M.duplicateMovers(M.addMover(emptyCourse("c", "c"), hinged), [1]);
    expect((course.movers[1].shape as Box).center).toEqual({ x: 2.5, y: 1.5 });
    expect(course.movers[1].id).toBe(2);
  });
});

describe("new boxes and changing a part's shape", () => {
  it("adds a valid box with every motion; a loose one is set down on the ground", () => {
    let c: CourseSpec = emptyCourse("c", "c");
    for (const kind of M.MOTION_KINDS) c = M.addMover(c, M.newMover(M.nextMoverId(c), kind, "box", { x: 5, y: 1 }, 0));
    expect(c.movers.every((m) => m.shape.type === "box")).toBe(true);
    expect(validateCourse(c)).toEqual([]);
    const loose = c.movers.find((m) => m.motion.type === "loose")!.shape as Box;
    close(loose.center.y - loose.half.y, 0.02 + 0.005, 1e-9); // its bottom on the ground's surface
    const slide = c.movers.find((m) => m.motion.type === "slide")!.shape as Box;
    expect(slide.center).toEqual({ x: 5, y: 1 });
  });
  it("keeps the centre and motion when the shape changes, and a loose part's footing", () => {
    const bar = M.newMover(1, "turn", "capsule", { x: 2, y: 1 });
    const asBox = M.withShapeKind(bar, "box");
    const b = asBox.shape as Box;
    expect(b.center).toEqual({ x: 2, y: 1 });
    expect(asBox.motion).toEqual(bar.motion);
    close(b.half.x, 1.05); // the bar's whole length
    // A box lying turned becomes a bar along its longer side.
    const tilted = M.withShapeKind(part(box(0, 0, 1, 0.1, Math.PI / 2)), "capsule").shape;
    expect(tilted.type === "capsule" && Math.abs(tilted.a.x) < 1e-6 && Math.abs(tilted.a.y - tilted.b.y) > 1).toBe(true);
    // A loose ball resting on the ground becomes a box resting on it.
    const ball = M.newMover(1, "loose", "circle", { x: 0, y: 1 }, 0);
    const crate = M.withShapeKind(ball, "box");
    close(S.moverShapeBounds(crate.shape).minY, S.moverShapeBounds(ball.shape).minY, 1e-4);
    for (const k of M.SHAPE_KINDS) for (const from of [bar, ball, crate]) expect(validateCourse(M.addMover(emptyCourse("c", "c"), M.withShapeKind(from, k)))).toEqual([]);
  });
  it("resizes from the panel about its centre, its rounding shrinking to fit", () => {
    const m = part(box(0, 0, 1, 1, 0, 0.5));
    const r = M.withBoxHalf(m, { x: 1, y: 0.2 }).shape as Box;
    expect(r.half).toEqual({ x: 1, y: 0.2 });
    expect(r.radius).toBe(0.2);
    expect(r.center).toEqual({ x: 0, y: 0 });
  });
});

describe("box validation (validate.rs)", () => {
  const errors = (shape: MoverShape) =>
    validateCourse(M.addMover(emptyCourse("c", "c"), part(shape, { type: "loose", density: 50 }, 7)))
      .filter((i) => i.severity === "error")
      .map((i) => i.message);
  it("accepts a sensible box", () => {
    expect(errors(box(1, 1, 0.3, 0.2))).toEqual([]);
  });
  it("rejects what validate.rs rejects, with its messages, naming the part", () => {
    expect(errors(box(1, 1, 0.001, 0.2))).toEqual(["Moving part 7: a box must be between 0.02 and 10 m wide and tall."]);
    expect(errors(box(1, 1, 0.3, 6))).toEqual(["Moving part 7: a box must be between 0.02 and 10 m wide and tall."]);
    expect(errors(box(1, 1, 0.3, 0.2, 0, 0.25))).toEqual(["Moving part 7: the corner rounding cannot be more than half the box's smaller side."]);
    expect(errors(box(1, 1, 0.3, 0.2, Number.NaN))).toEqual(["Moving part 7: its angle is not a valid number."]);
    expect(errors(box(1, 1, 0.3, 0.2, 0, 0.001))).toEqual(["Moving part 7: the corner rounding must be at least 0.01 m."]);
    expect(errors(box(1e5, 1, 0.3, 0.2))).toEqual(["Moving part 7: its position is out of range."]);
    // Out of range when any corner is, not only the centre (the course extent is 2000 m).
    expect(errors(box(1999, 1, 3, 0.2))).toEqual(["Moving part 7: its position is out of range."]);
    expect(errors(box(1996, 1, 3, 0.2))).toEqual([]);
    const issue = validateCourse(M.addMover(emptyCourse("c", "c"), part(box(1, 1, 0.3, 0.2, 0, 0.25), undefined, 7)))[0];
    expect(issue.target).toEqual({ type: "mover", id: 7 });
    expect(issueMover(issue)).toBe(7);
  });
});

describe("drawing a box in a mirrored replay", () => {
  // A leftward course runs mirrored: the simulator turns the reflected box with
  // the reflected motion. Reflecting that back must be the authored box moved
  // by the authored motion.
  const turning = part(box(10, 1, 1, 0.1, 0.3, 0.05), { type: "turn", pivot: { x: 11, y: 1 }, speed: 0.8 });
  const sliding = part(box(4, 1, 0.75, 0.1, -0.2), { type: "slide", travel: { x: 3, y: 0.5 }, period: 6 });
  it("puts it where the authored motion would", () => {
    for (const m of [turning, sliding]) {
      for (const t of [0.4, 1.7, 3.9]) {
        const drawn = M.moverShapeAt(m, M.scheduledTransform(M.mirroredMover(m), t)!, true) as Box;
        const expected = M.moverShapeAt(m, M.scheduledTransform(m, t)!, false) as Box;
        near(drawn.center, expected.center, 1e-4);
        close(Math.cos(drawn.angle), Math.cos(expected.angle), 1e-5);
        close(Math.sin(drawn.angle), Math.sin(expected.angle), 1e-5);
      }
    }
  });
  it("turns it the authored way round: a +0.5 rad turn in the mirrored run is −0.5 rad as authored", () => {
    const b = part(box(2, 0, 1, 0.5, 0.2));
    const s = M.moverShapeAt(b, M.rotationAbout({ x: -2, y: 0 }, 0.5), true) as Box;
    near(s.center, { x: 2, y: 0 });
    close(s.angle, 0.2 - 0.5);
  });
  it("traces the rounded, turned outline on the canvas", () => {
    const arcs: Array<{ x: number; y: number; r: number; a0: number; a1: number }> = [];
    const ctx = {
      moveTo() {},
      closePath() {},
      arc(x: number, y: number, r: number, a0: number, a1: number) {
        arcs.push({ x, y, r, a0, a1 });
      },
    } as unknown as CanvasRenderingContext2D;
    const b = box(1, 1, 1, 0.5, Math.PI / 2, 0.1);
    moverPath(ctx, b, 0.05);
    expect(arcs).toHaveLength(4);
    // The corner arcs are centred inside the corners by the rounding, grown by the inflation.
    const inner = S.boxCorners({ center: b.center, half: { x: 0.9, y: 0.4 }, angle: b.angle });
    arcs.forEach((a, i) => {
      near(a, inner[i]);
      close(a.r, 0.15);
      close(a.a0, Math.PI / 2 + (i * Math.PI) / 2);
      close(a.a1 - a.a0, Math.PI / 2);
    });
  });
});

describe("the mock with boxes", () => {
  it("can put a box among the loose things, valid", () => {
    const found = [];
    for (let seed = 1; seed <= 30; seed++) {
      const c = generateCourse({ seed, difficulty: 0.7, scale: 0.6, length: 30, features: ["flat", "loose"] });
      expect(validateCourse(c).filter((i) => i.severity === "error")).toEqual([]);
      found.push(...c.movers.filter((m) => m.shape.type === "box"));
    }
    expect(found.length).toBeGreaterThan(0);
    expect(found.every((m) => m.motion.type === "loose")).toBe(true);
    // Mirroring a generated course mirrors its boxes.
    const c = generateCourse({ seed: 2, difficulty: 0.7, scale: 0.6, length: 30, features: ["flat", "loose"] });
    expect(mirrorCourse(c).movers.map((m) => m.shape)).toEqual(c.movers.map((m) => S.mirroredMoverShape(m.shape)));
  });
  it("moves scheduled boxes by the contract's formulas, shoves loose ones and tips hinged ones", () => {
    const movers: MovingPart[] = [
      part(box(4, 1, 0.75, 0.1), { type: "slide", travel: { x: 3, y: 0 }, period: 6 }, 1),
      part(box(10, 1, 1, 0.1), { type: "turn", pivot: { x: 10, y: 1 }, speed: 0.5 }, 2),
      part(box(16, 0.3, 0.25, 0.25), { type: "loose", density: 50 }, 3),
      part(box(20, 0.5, 2, 0.05), { type: "hinge", pivot: { x: 20, y: 0.5 }, density: 60, limits: { min: -0.3, max: 0.3 }, damping: 2 }, 4),
    ];
    const world = new MockMovers(movers);
    const out = new Float32Array(12);
    world.step(1.5, 0, 1, out, 0);
    const slide = M.scheduledTransform(movers[0], 1.5)!;
    const turn = M.scheduledTransform(movers[1], 1.5)!;
    expect(Array.from(out.slice(0, 6)).map((v) => Number(v.toFixed(4)))).toEqual([...slide, ...turn].map((v) => Number(v.toFixed(4))));
    // The robot's front reaches 0.5 m into the loose box: shoved by that, not turned.
    world.step(2, 15, 16.25, out, 0);
    close(out[6], 16.25 - 15.75, 1e-6);
    expect(out[8]).toBe(0);
    // On the right half of the seesaw it tips that way (clockwise), within its limits.
    for (let i = 0; i < 60; i++) world.step(3 + i / 60, 21, 22, out, 0);
    expect(out[11]).toBeLessThan(0);
    expect(out[11]).toBeGreaterThanOrEqual(-0.3);
  });
});
