import { describe, expect, it } from "vitest";
import {
  addStroke,
  deletePoints,
  emptyCourse,
  eraseCircle,
  groundYOnLine,
  insertPoint,
  insertStamp,
  snapToGround,
  stampShape,
} from "./course";
import { validateCourse } from "./validate";
import type { CourseSpec } from "../api/types";

const flat = (): CourseSpec => ({ ...emptyCourse("c", "C"), terrain: [{ points: [{ x: 0, y: 0 }, { x: 10, y: 0 }] }] });

describe("course ops", () => {
  it("snaps flags to the highest surface not far above the cursor", () => {
    const c: CourseSpec = {
      ...flat(),
      terrain: [
        { points: [{ x: 0, y: 0 }, { x: 10, y: 0 }] },
        { points: [{ x: 4, y: 2 }, { x: 6, y: 2 }] },
      ],
    };
    expect(snapToGround(c, { x: 5, y: 1 })).toEqual({ x: 5, y: 0 });
    expect(snapToGround(c, { x: 5, y: 3 })).toEqual({ x: 5, y: 2 });
    expect(snapToGround(c, { x: 20, y: 3 })).toEqual({ x: 10, y: 0 });
  });

  it("stamps stairs up and raises the rest of the line", () => {
    const c = insertStamp(flat(), "stairs_up", { width: 2, height: 1, count: 2 }, { x: 3, y: 0.1 });
    expect(c.terrain).toHaveLength(1);
    expect(c.terrain[0].points).toEqual([
      { x: 0, y: 0 },
      { x: 3, y: 0 },
      { x: 3, y: 0.5 },
      { x: 4, y: 0.5 },
      { x: 4, y: 1 },
      { x: 5, y: 1 },
      { x: 10, y: 1 },
    ]);
    expect(groundYOnLine(c.terrain[0].points, 7)).toBe(1);
  });

  it("stamps a pit, and an open gap splits the line", () => {
    const pit = insertStamp(flat(), "pit", { width: 1, height: 0.5, count: 1 }, { x: 5, y: 0 });
    expect(pit.terrain[0].points).toHaveLength(6);
    const gap = insertStamp(flat(), "gap", { width: 1, height: 0.5, count: 1 }, { x: 5, y: 0 });
    expect(gap.terrain).toHaveLength(2);
    expect(gap.terrain[0].points.at(-1)).toEqual({ x: 5, y: -0.5 });
    expect(gap.terrain[1].points[0]).toEqual({ x: 6, y: -0.5 });
  });

  it("respects lines drawn right-to-left", () => {
    const c: CourseSpec = { ...flat(), terrain: [{ points: [{ x: 10, y: 0 }, { x: 0, y: 0 }] }] };
    const out = insertStamp(c, "ramp_up", { width: 2, height: 1, count: 1 }, { x: 4, y: 0 });
    const pts = out.terrain[0].points;
    expect(pts[0]).toEqual({ x: 10, y: 1 });
    expect(pts.at(-1)).toEqual({ x: 0, y: 0 });
  });

  it("stamps into empty space as a new line", () => {
    const c = { ...flat(), terrain: [] };
    const out = insertStamp(c, "bumps", { width: 2, height: 0.2, count: 2 }, { x: 0, y: 5 });
    expect(out.terrain).toHaveLength(1);
    expect(stampShape("bumps", { width: 2, height: 0.2, count: 2 }).at(-1)!.y).toBeCloseTo(0);
  });

  it("erases a hole through a segment", () => {
    const c = eraseCircle(flat(), { x: 5, y: 0 }, 1);
    expect(c.terrain.map((l) => l.points)).toEqual([
      [{ x: 0, y: 0 }, { x: 4, y: 0 }],
      [{ x: 6, y: 0 }, { x: 10, y: 0 }],
    ]);
    expect(eraseCircle(flat(), { x: 5, y: 5 }, 1)).toEqual(flat());
  });

  it("extends a line when a stroke starts at its end", () => {
    const { course, line } = addStroke(flat(), [{ x: 10.05, y: 0 }, { x: 12, y: 1 }], 0.2);
    expect(line).toBe(0);
    expect(course.terrain[0].points.at(-1)).toEqual({ x: 12, y: 1 });
    const pre = addStroke(flat(), [{ x: 0, y: 0.05 }, { x: -2, y: 1 }], 0.2).course;
    expect(pre.terrain[0].points[0]).toEqual({ x: -2, y: 1 });
    const fresh = addStroke(flat(), [{ x: 3, y: 3 }, { x: 4, y: 3 }], 0.2);
    expect(fresh.line).toBe(1);
  });

  it("inserts and deletes points", () => {
    let c = insertPoint(flat(), 0, 1, { x: 5, y: 1 });
    expect(c.terrain[0].points).toHaveLength(3);
    c = deletePoints(c, [{ line: 0, index: 1 }, { line: 0, index: 2 }]);
    expect(c.terrain).toHaveLength(0);
    expect(validateCourse(c)[0].message).toBe("The course has no terrain.");
  });
});
