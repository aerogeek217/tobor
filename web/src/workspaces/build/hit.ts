// Hit testing for the robot editor (rest pose, design space).
import type { RobotSpec, Vec2 } from "../../api/types";
import { dist, fromAngle, add } from "../../model/geometry";
import { shapeCenter, topPartAt } from "../../model/robot";
import { idsOf, type Handle } from "../../model/robotEdits";
import { contactGlyphPoint } from "../../render/drawRobot";
import type { Viewport } from "../../render/viewport";

export type Hit =
  | { kind: "handle"; partId: number; handle: Handle; at: Vec2 }
  | { kind: "limit"; jointId: number; which: "min" | "max"; at: Vec2 }
  | { kind: "ray"; sensorId: number; at: Vec2 }
  | { kind: "item"; key: string };

/** Radius (px) of the selected joint's limit arc; matches drawRobot. */
export const LIMIT_ARC_PX = 30;

/** Rest direction of a joint's limit arc (from the anchor toward part b's centre). */
export function jointRefAngle(r: RobotSpec, jointId: number): number {
  const j = r.joints.find((x) => x.id === jointId);
  const b = j && r.parts.find((p) => p.id === j.b);
  if (!j || !b) return 0;
  const c = shapeCenter(b.shape);
  return Math.atan2(c.y - j.anchor.y, c.x - j.anchor.x);
}

/** Where a bone's thickness handle sits: on its outline, beside the middle of its spine. */
export function capsuleRadiusHandle(s: { a: Vec2; b: Vec2; radius: number }): Vec2 {
  const dx = s.b.x - s.a.x;
  const dy = s.b.y - s.a.y;
  const len = Math.hypot(dx, dy);
  // Perpendicular, on the upper side; straight up for a zero-length bone.
  let nx = len > 1e-9 ? -dy / len : 0;
  let ny = len > 1e-9 ? dx / len : 1;
  if (ny < 0 || (ny === 0 && nx < 0)) {
    nx = -nx;
    ny = -ny;
  }
  return { x: (s.a.x + s.b.x) / 2 + nx * s.radius, y: (s.a.y + s.b.y) / 2 + ny * s.radius };
}

/** Every draggable handle of the current selection. */
export function selectionHandles(r: RobotSpec, selection: string[], view: Viewport): Hit[] {
  const out: Hit[] = [];
  const parts = idsOf(selection, "part");
  const joints = idsOf(selection, "joint");
  const sensors = idsOf(selection, "sensor");
  for (const p of r.parts) {
    if (!parts.has(p.id)) continue;
    const s = p.shape;
    if (s.type === "capsule") {
      out.push({ kind: "handle", partId: p.id, handle: "a", at: s.a }, { kind: "handle", partId: p.id, handle: "b", at: s.b });
      out.push({ kind: "handle", partId: p.id, handle: "radius", at: capsuleRadiusHandle(s) });
    } else {
      out.push({ kind: "handle", partId: p.id, handle: "radius", at: add(s.center, fromAngle(Math.PI / 4, s.radius)) });
    }
  }
  for (const j of r.joints) {
    if (!joints.has(j.id) || !j.limits) continue;
    const ref = jointRefAngle(r, j.id);
    const R = LIMIT_ARC_PX / view.scale;
    out.push(
      { kind: "limit", jointId: j.id, which: "min", at: add(j.anchor, fromAngle(ref + j.limits.min, R)) },
      { kind: "limit", jointId: j.id, which: "max", at: add(j.anchor, fromAngle(ref + j.limits.max, R)) },
    );
  }
  for (const s of r.sensors) {
    if (!sensors.has(s.id) || s.type !== "rangefinder") continue;
    out.push({ kind: "ray", sensorId: s.id, at: add(s.origin, fromAngle(s.angle, s.range)) });
  }
  return out;
}

export function hitTest(r: RobotSpec, selection: string[], view: Viewport, p: Vec2): Hit | null {
  const px = 1 / view.scale;
  let best: Hit | null = null;
  let bd = 7 * px;
  for (const h of selectionHandles(r, selection, view)) {
    if (h.kind === "item") continue;
    const d = dist(h.at, p);
    if (d <= bd) {
      bd = d;
      best = h;
    }
  }
  if (best) return best;

  let item: string | null = null;
  bd = 8 * px;
  for (const j of r.joints) {
    const d = dist(j.anchor, p);
    if (d <= bd) {
      bd = d;
      item = `joint:${j.id}`;
    }
  }
  for (const s of r.sensors) {
    let at: Vec2 | null = null;
    if (s.type === "rangefinder") at = s.origin;
    else {
      const part = r.parts.find((x) => x.id === s.part);
      if (part) at = contactGlyphPoint(part.shape);
    }
    if (!at) continue;
    const d = dist(at, p);
    if (d < bd) {
      bd = d;
      item = `sensor:${s.id}`;
    }
  }
  if (item) return { kind: "item", key: item };
  const part = topPartAt(r, p, 3 * px);
  return part ? { kind: "item", key: `part:${part.id}` } : null;
}

/** Selection keys whose reference point lies inside the box. */
export function keysInBox(r: RobotSpec, a: Vec2, b: Vec2): string[] {
  const minX = Math.min(a.x, b.x);
  const maxX = Math.max(a.x, b.x);
  const minY = Math.min(a.y, b.y);
  const maxY = Math.max(a.y, b.y);
  const inside = (q: Vec2) => q.x >= minX && q.x <= maxX && q.y >= minY && q.y <= maxY;
  const out: string[] = [];
  for (const p of r.parts) if (inside(shapeCenter(p.shape))) out.push(`part:${p.id}`);
  for (const j of r.joints) if (inside(j.anchor)) out.push(`joint:${j.id}`);
  for (const s of r.sensors) if (s.type === "rangefinder" && inside(s.origin)) out.push(`sensor:${s.id}`);
  return out;
}
