// Pointer interaction and overlay for the course editor.
import { useMemo, useRef, useState } from "react";
import type { CourseSpec, Vec2 } from "../../api/types";
import type { CanvasHandlers, CanvasPointer } from "../../components/WorldCanvas";
import { useCourseEditor } from "../../state/courseStore";
import { dist, rdp, snapTo, snapV, sub, tidy, tidyV } from "../../model/geometry";
import * as C from "../../model/course";
import * as M from "../../model/movers";
import { worldToScreen, worldTransform, type Viewport } from "../../render/viewport";
import { moverPath } from "../../render/drawMovers";
import { LIMITS } from "../../api/types";
import { theme } from "../../render/theme";

type Drag =
  | { kind: "stroke"; pts: Vec2[] }
  | { kind: "points"; start: Vec2; refs: C.PointRef[]; moved: boolean }
  | { kind: "flag"; which: "start" | "goal" }
  | { kind: "radius" }
  | { kind: "erase" }
  | { kind: "marquee"; start: Vec2; cur: Vec2; base: string[] }
  | { kind: "mover"; handle: M.MoverHandle; id: number; ids: number[]; start: Vec2; moved: boolean };

const st = () => useCourseEditor.getState();
const doc = () => st().history.present;
const refKey = (r: C.PointRef) => `${r.line}:${r.index}`;
export const parseRef = (k: string): C.PointRef => {
  const [line, index] = k.split(":").map(Number);
  return { line, index };
};

/** Which flag (if any) is under a screen point: the pole and pennant area. */
function flagAt(c: CourseSpec, view: Viewport, screen: Vec2): "start" | "goal" | null {
  for (const which of ["goal", "start"] as const) {
    const p = worldToScreen(view, c[which]);
    if (screen.x >= p.x - 6 && screen.x <= p.x + 20 && screen.y >= p.y - 40 && screen.y <= p.y + 6) return which;
  }
  return null;
}

function radiusHandle(c: CourseSpec): Vec2 {
  return { x: c.goal.x + c.goal_radius, y: c.goal.y };
}

/** Snapping turns a box in steps of this many radians (15°). */
const ANGLE_STEP = Math.PI / 12;

/** The handle of the one selected moving part under a screen point, if any. */
function moverHandleAt(c: CourseSpec, sel: number[], view: Viewport, screen: Vec2): { id: number; handle: M.MoverHandle } | null {
  if (sel.length !== 1) return null;
  const m = M.moversOf(c).find((x) => x.id === sel[0]);
  if (!m) return null;
  for (const h of M.moverHandles(m, 1 / view.scale)) {
    const q = worldToScreen(view, h.at);
    if (Math.hypot(q.x - screen.x, q.y - screen.y) <= 7) return { id: m.id, handle: h.handle };
  }
  return null;
}

/** The cursor over a moving part's handle: a resize arrow along a box's turned side or corner. */
function handleCursor(c: CourseSpec, id: number, handle: M.MoverHandle): string {
  const m = M.moversOf(c).find((x) => x.id === id);
  if (!m || m.shape.type !== "box" || !(handle.startsWith("corner") || handle.startsWith("side"))) return "grab";
  const i = Number(handle.slice(-1));
  // Direction from the centre to the handle in the box's frame, turned by its angle.
  const local = handle.startsWith("corner") ? Math.PI / 4 + (i * Math.PI) / 2 : (i * Math.PI) / 2;
  const deg = (((((local + m.shape.angle) * 180) / Math.PI) % 180) + 180) % 180;
  const k = Math.round(deg / 45) % 4;
  return ["ew-resize", "nesw-resize", "ns-resize", "nwse-resize"][k];
}

/** Ground height under a point (for setting loose parts down), or null. */
function groundBelow(c: CourseSpec, p: Vec2): number | null {
  const g = C.snapToGround(c, p, 0.05);
  return g.x === p.x && g.y <= p.y + 0.05 ? g.y : null;
}

export function useCourseController() {
  const drag = useRef<Drag | null>(null);
  const pending = useRef<Vec2[]>([]);
  const cursorWorld = useRef<Vec2 | null>(null);
  const [cursor, setCursor] = useState("crosshair");
  const [status, setStatus] = useState<string | null>(null);
  const [, bump] = useState(0);

  /**
   * The drag in progress. Every drag holds a gesture open in the store and is
   * over as soon as that gesture is: Escape cancels it, and undo, redo, revert
   * and loading a document end it. What the pointer does after that is no
   * longer part of the drag.
   */
  const dragging = (): Drag | null => {
    if (drag.current && st().history.gestureBase === null) drag.current = null;
    return drag.current;
  };

  const snapP = (p: Vec2) => (st().snap ? snapV(p, st().snapStep) : tidyV(p));
  const snapX = (p: Vec2) => (st().snap ? { x: snapTo(p.x, st().snapStep), y: p.y } : p);

  const finishLine = () => {
    const pts = pending.current;
    pending.current = [];
    bump((n) => n + 1);
    if (pts.length < 2) return;
    const s = st();
    s.apply((c) => C.addStroke(c, pts, 10 / s.view.scale).course);
  };

  const handlers: CanvasHandlers = useMemo(() => {
    const down = ({ world, screen, event }: CanvasPointer) => {
      const s = st();
      const c = doc();
      const px = 1 / s.view.scale;
      setStatus(null);
      // Flags and the goal radius can be dragged from the edit and flag tools.
      if (s.tool === "edit" || s.tool === "start" || s.tool === "goal") {
        const rh = worldToScreen(s.view, radiusHandle(c));
        if ((s.tool === "edit" || s.tool === "goal") && Math.hypot(rh.x - screen.x, rh.y - screen.y) <= 7) {
          s.beginGesture();
          drag.current = { kind: "radius" };
          return;
        }
        const f = flagAt(c, s.view, screen);
        if (f && (s.tool === "edit" || s.tool === f)) {
          s.beginGesture();
          drag.current = { kind: "flag", which: f };
          return;
        }
      }
      // Moving parts: their handles and bodies, from the edit and part tools.
      if (s.tool === "edit" || s.tool === "mover") {
        const h = moverHandleAt(c, s.moverSelection, s.view, screen);
        if (h) {
          s.beginGesture();
          drag.current = { kind: "mover", handle: h.handle, id: h.id, ids: [h.id], start: world, moved: false };
          return;
        }
        const onPoint = s.tool === "edit" && C.nearestPoint(c, world, 8 * px);
        const hit = onPoint ? null : M.moverAt(c, world, 4 * px);
        if (hit) {
          if (event.altKey) {
            s.apply((d) => M.deleteMovers(d, [hit.id]));
            s.set({ moverSelection: s.moverSelection.filter((id) => id !== hit.id) });
            return;
          }
          let sel = s.moverSelection;
          if (event.shiftKey) {
            sel = sel.includes(hit.id) ? sel.filter((k) => k !== hit.id) : [...sel, hit.id];
            s.set({ moverSelection: sel, selection: [] });
            if (!sel.includes(hit.id)) return;
          } else if (!sel.includes(hit.id)) {
            sel = [hit.id];
            s.set({ moverSelection: sel, selection: [] });
          }
          s.beginGesture();
          drag.current = { kind: "mover", handle: "body", id: hit.id, ids: sel, start: world, moved: false };
          return;
        }
        if (s.tool === "mover") {
          // Empty space: place a new part of the chosen kind and select it.
          if (M.moversOf(c).length >= LIMITS.MAX_MOVING_PARTS) {
            setStatus(`A course holds at most ${LIMITS.MAX_MOVING_PARTS} moving parts.`);
            return;
          }
          const at = snapP(world);
          const id = M.nextMoverId(c);
          s.apply((d) => M.addMover(d, M.newMover(id, s.moverKind, s.moverShape, at, groundBelow(d, at))));
          s.set({ moverSelection: [id], selection: [] });
          setStatus(`Added moving part ${id}: ${M.MOTION_LABEL[s.moverKind].toLowerCase()}. Drag its handles to set it up.`);
          return;
        }
        if (s.moverSelection.length && !event.shiftKey) s.set({ moverSelection: [] });
      }
      switch (s.tool) {
        case "draw":
          s.beginGesture();
          drag.current = { kind: "stroke", pts: [tidyV(world)] };
          break;
        case "line": {
          const p = snapP(world);
          const last = pending.current[pending.current.length - 1];
          if (!last || dist(last, p) * s.view.scale > 3) pending.current = [...pending.current, p];
          bump((n) => n + 1);
          break;
        }
        case "edit": {
          const hit = C.nearestPoint(c, world, 8 * px);
          if (hit) {
            const key = refKey(hit);
            if (event.altKey) {
              s.apply((d) => C.deletePoints(d, [hit]));
              s.set({ selection: [] });
              return;
            }
            let sel = s.selection;
            if (event.shiftKey) {
              sel = sel.includes(key) ? sel.filter((k) => k !== key) : [...sel, key];
              s.set({ selection: sel });
              if (!sel.includes(key)) return;
            } else if (!sel.includes(key)) {
              sel = [key];
              s.set({ selection: sel, moverSelection: [] });
            }
            s.beginGesture();
            drag.current = { kind: "points", start: world, refs: sel.map(parseRef), moved: false };
            return;
          }
          const seg = C.nearestSegment(c, world, 6 * px);
          if (seg) {
            // Insert first (its own undo step) so the drag's base contains the new point.
            s.apply((d) => C.insertPoint(d, seg.line, seg.index, seg.point));
            s.beginGesture();
            const ref = { line: seg.line, index: seg.index };
            s.set({ selection: [refKey(ref)] });
            drag.current = { kind: "points", start: seg.point, refs: [ref], moved: true };
            return;
          }
          s.beginGesture();
          drag.current = { kind: "marquee", start: world, cur: world, base: event.shiftKey ? s.selection : [] };
          if (!event.shiftKey) s.set({ selection: [] });
          break;
        }
        case "erase":
          s.beginGesture();
          drag.current = { kind: "erase" };
          s.apply((d) => C.eraseCircle(d, world, s.eraserPx * px));
          break;
        case "stamp": {
          const at = snapX(world);
          s.apply((d) => C.insertStamp(d, s.stamp, s.stampParams, at));
          s.set({ selection: [] });
          break;
        }
        case "start":
        case "goal": {
          s.beginGesture();
          drag.current = { kind: "flag", which: s.tool };
          const p = C.snapToGround(c, snapX(world));
          const which = s.tool;
          s.apply((d) => ({ ...d, [which]: p }));
          break;
        }
      }
    };

    const move = ({ world, screen }: CanvasPointer) => {
      cursorWorld.current = world;
      const s = st();
      const c = doc();
      const px = 1 / s.view.scale;
      const d = dragging();
      if (!d) {
        // Hover feedback.
        const mh = s.tool === "edit" || s.tool === "mover" ? moverHandleAt(c, s.moverSelection, s.view, screen) : null;
        if (s.tool === "edit") {
          const hp = mh ? null : C.nearestPoint(c, world, 8 * px);
          const hm = mh || hp ? null : M.moverAt(c, world, 4 * px);
          const hs = hp || hm || mh ? null : C.nearestSegment(c, world, 6 * px);
          const flag = flagAt(c, s.view, screen);
          const rh = worldToScreen(s.view, radiusHandle(c));
          const onRadius = Math.hypot(rh.x - screen.x, rh.y - screen.y) <= 7;
          const hoverMover = hm ? hm.id : null;
          if (s.hoverMover !== hoverMover || s.hoverPoint !== (hp ? refKey(hp) : null) || s.hoverLine !== (hs ? hs.line : hp ? hp.line : null)) {
            s.set({ hoverPoint: hp ? refKey(hp) : null, hoverLine: hs ? hs.line : hp ? hp.line : null, hoverMover });
          }
          setCursor(mh ? handleCursor(c, mh.id, mh.handle) : hp || flag || hm ? "move" : onRadius ? "ew-resize" : hs ? "copy" : "default");
        } else if (s.tool === "mover") {
          const hm = mh ? null : M.moverAt(c, world, 4 * px);
          const hoverMover = hm ? hm.id : null;
          if (s.hoverMover !== hoverMover || s.hoverPoint !== null || s.hoverLine !== null) s.set({ hoverMover, hoverPoint: null, hoverLine: null });
          setCursor(mh ? handleCursor(c, mh.id, mh.handle) : hm ? "move" : "copy");
        } else {
          if (s.hoverPoint !== null || s.hoverLine !== null || s.hoverMover !== null) s.set({ hoverPoint: null, hoverLine: null, hoverMover: null });
          setCursor(s.tool === "erase" ? "none" : "crosshair");
        }
        return;
      }
      switch (d.kind) {
        case "stroke": {
          const last = d.pts[d.pts.length - 1];
          if (dist(last, world) * s.view.scale >= 2) d.pts.push(tidyV(world));
          break;
        }
        case "points": {
          let delta = sub(world, d.start);
          if (s.snap) delta = { x: snapTo(delta.x, s.snapStep), y: snapTo(delta.y, s.snapStep) };
          if (!d.moved && Math.hypot(delta.x, delta.y) * s.view.scale < 2) return;
          d.moved = true;
          s.previewFromBase((base) => C.movePoints(base, d.refs, delta));
          break;
        }
        case "flag": {
          const p = C.snapToGround(doc(), snapX(world));
          s.previewFromBase((base) => ({ ...base, [d.which]: p }));
          break;
        }
        case "mover": {
          let delta = sub(world, d.start);
          if (s.snap) delta = { x: snapTo(delta.x, s.snapStep), y: snapTo(delta.y, s.snapStep) };
          if (!d.moved && Math.hypot(delta.x, delta.y) * s.view.scale < 2) return;
          d.moved = true;
          // A box turns to where the pointer is (in 15° steps when snapping), not to a grid point.
          const turning = d.handle === "rotate";
          const p = turning ? world : snapP(world);
          const opts = { angleStep: turning && s.snap ? ANGLE_STEP : undefined };
          if (d.handle === "body") s.previewFromBase((base) => M.translateMovers(base, d.ids, delta));
          else s.previewFromBase((base) => M.updateMover(base, d.id, (m) => M.dragMoverHandle(m, d.handle, p, delta, opts)));
          break;
        }
        case "radius": {
          const r = Math.min(10, Math.max(0.05, tidy(dist(world, doc().goal), 0.01)));
          s.previewFromBase((base) => ({ ...base, goal_radius: r }));
          break;
        }
        case "erase":
          s.apply((dd) => C.eraseCircle(dd, world, s.eraserPx * px));
          break;
        case "marquee": {
          d.cur = world;
          const minX = Math.min(d.start.x, world.x);
          const maxX = Math.max(d.start.x, world.x);
          const minY = Math.min(d.start.y, world.y);
          const maxY = Math.max(d.start.y, world.y);
          const keys: string[] = [];
          c.terrain.forEach((pl, line) =>
            pl.points.forEach((q, index) => {
              if (q.x >= minX && q.x <= maxX && q.y >= minY && q.y <= maxY) keys.push(`${line}:${index}`);
            }),
          );
          s.set({ selection: [...new Set([...d.base, ...keys])] });
          break;
        }
      }
    };

    const up = () => {
      const s = st();
      const d = dragging();
      drag.current = null;
      if (!d) return;
      if (d.kind === "stroke") {
        if (d.pts.length < 2) {
          setStatus("Drag to draw ground.");
        } else {
          const simplified = rdp(d.pts, 1.5 / s.view.scale);
          const before = doc().terrain.length;
          const { course, line } = C.addStroke(doc(), simplified, 10 / s.view.scale);
          s.apply(() => course);
          setStatus(`${line < before ? "Extended line" : "New line"}: ${simplified.length} points, simplified from ${d.pts.length}.`);
        }
      }
      s.endGesture();
    };

    return {
      down,
      move,
      up,
      doubleClick: () => {
        if (st().tool === "line") finishLine();
      },
      leave: () => {
        cursorWorld.current = null;
      },
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const drawOverlay = (ctx: CanvasRenderingContext2D, view: Viewport) => {
    const s = st();
    const c = doc();
    const S = (p: Vec2) => worldToScreen(view, p);
    ctx.save();
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    const d = dragging();
    const cw = cursorWorld.current;

    if (d?.kind === "stroke" && d.pts.length > 1) {
      ctx.beginPath();
      d.pts.forEach((p, i) => (i ? ctx.lineTo(S(p).x, S(p).y) : ctx.moveTo(S(p).x, S(p).y)));
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (s.tool === "line" && pending.current.length) {
      ctx.beginPath();
      pending.current.forEach((p, i) => (i ? ctx.lineTo(S(p).x, S(p).y) : ctx.moveTo(S(p).x, S(p).y)));
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 2;
      ctx.stroke();
      if (cw) {
        const last = S(pending.current[pending.current.length - 1]);
        const nxt = S(snapP(cw));
        ctx.beginPath();
        ctx.moveTo(last.x, last.y);
        ctx.lineTo(nxt.x, nxt.y);
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      for (const p of pending.current) {
        const q = S(p);
        ctx.fillStyle = theme.accent;
        ctx.fillRect(q.x - 3, q.y - 3, 6, 6);
      }
    }
    if (d?.kind === "marquee") {
      const a = S(d.start);
      const b = S(d.cur);
      ctx.fillStyle = "rgba(255,138,61,0.06)";
      ctx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1;
      ctx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
      ctx.setLineDash([]);
    }
    // Goal radius handle.
    if (s.tool === "edit" || s.tool === "goal") {
      const h = S(radiusHandle(c));
      ctx.beginPath();
      ctx.arc(h.x, h.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = theme.bg;
      ctx.fill();
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    // Handles of the one selected moving part.
    if ((s.tool === "edit" || s.tool === "mover") && s.moverSelection.length === 1) {
      const m = M.moversOf(c).find((x) => x.id === s.moverSelection[0]);
      if (m) {
        ctx.font = `10px ${theme.font}`;
        ctx.textBaseline = "middle";
        const sh = m.shape;
        if (sh.type === "box") {
          // A stem from the middle of the top side to the turning handle.
          const top = S(M.rotateHandleAt(sh, 0));
          const knob = S(M.rotateHandleAt(sh, 1 / view.scale));
          ctx.beginPath();
          ctx.moveTo(top.x, top.y);
          ctx.lineTo(knob.x, knob.y);
          ctx.strokeStyle = theme.accent;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        for (const h of M.moverHandles(m, 1 / view.scale)) {
          const q = S(h.at);
          ctx.beginPath();
          if (h.handle === "pivot") ctx.arc(q.x, q.y, 5, 0, Math.PI * 2);
          else if (h.handle === "rotate") ctx.arc(q.x, q.y, 4.5, 0, Math.PI * 2);
          else if (h.handle.startsWith("side")) ctx.rect(q.x - 3, q.y - 3, 6, 6);
          else if (h.handle === "travel") {
            ctx.moveTo(q.x, q.y - 6);
            ctx.lineTo(q.x + 6, q.y);
            ctx.lineTo(q.x, q.y + 6);
            ctx.lineTo(q.x - 6, q.y);
            ctx.closePath();
          } else ctx.rect(q.x - 4, q.y - 4, 8, 8);
          ctx.fillStyle = theme.bg;
          ctx.fill();
          ctx.strokeStyle = theme.accent;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          if (h.handle === "travel" || h.handle === "pivot") {
            ctx.fillStyle = theme.accent;
            ctx.textAlign = "left";
            ctx.fillText(h.handle === "travel" ? "travels to" : "pivot", q.x + 9, q.y - 9);
          }
        }
      }
    }
    if (cw) {
      const p = S(cw);
      if (s.tool === "mover" && !d && s.hoverMover === null && !moverHandleAt(c, s.moverSelection, view, p)) {
        // Where a new part would go.
        const at = snapP(cw);
        const ghost = M.newMover(0, s.moverKind, s.moverShape, at, groundBelow(c, at));
        ctx.save();
        ctx.setTransform(...worldTransform(view));
        ctx.beginPath();
        moverPath(ctx, ghost.shape);
        ctx.setLineDash([4 / view.scale, 3 / view.scale]);
        ctx.strokeStyle = theme.cool;
        ctx.lineWidth = 1.25 / view.scale;
        ctx.stroke();
        ctx.restore();
      }
      if (s.tool === "erase") {
        ctx.beginPath();
        ctx.arc(p.x, p.y, s.eraserPx, 0, Math.PI * 2);
        ctx.strokeStyle = theme.danger;
        ctx.lineWidth = 1.25;
        ctx.stroke();
        ctx.fillStyle = "rgba(255,84,104,0.08)";
        ctx.fill();
      } else if (s.tool === "stamp" && !d) {
        const at = snapX(cw);
        const line = C.groundLineAt(c, at);
        const y0 = line >= 0 ? (C.groundYOnLine(c.terrain[line].points, at.x) ?? at.y) : at.y;
        const shape = C.stampShape(s.stamp, s.stampParams);
        ctx.beginPath();
        shape.forEach((q, i) => {
          const sp = S({ x: at.x + q.x, y: y0 + q.y });
          if (i) ctx.lineTo(sp.x, sp.y);
          else ctx.moveTo(sp.x, sp.y);
        });
        ctx.strokeStyle = theme.accent;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
        const o = S({ x: at.x, y: y0 });
        ctx.beginPath();
        ctx.arc(o.x, o.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = theme.accent;
        ctx.fill();
      } else if (s.tool === "start" || s.tool === "goal") {
        const g = S(C.snapToGround(c, snapX(cw)));
        ctx.beginPath();
        ctx.moveTo(g.x, g.y);
        ctx.lineTo(g.x, g.y - 34);
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = theme.accent;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.setLineDash([]);
      } else if (s.tool === "line" || s.tool === "draw") {
        const q = S(s.tool === "line" ? snapP(cw) : cw);
        ctx.beginPath();
        ctx.moveTo(q.x - 6, q.y);
        ctx.lineTo(q.x + 6, q.y);
        ctx.moveTo(q.x, q.y - 6);
        ctx.lineTo(q.x, q.y + 6);
        ctx.strokeStyle = theme.accent;
        ctx.lineWidth = 1;
        ctx.stroke();
        // Show where a new stroke would join an existing line end.
        const joinPx = 10;
        for (const pl of c.terrain) {
          for (const e of [pl.points[0], pl.points[pl.points.length - 1]]) {
            if (!e) continue;
            const es = S(e);
            if (Math.hypot(es.x - q.x, es.y - q.y) <= joinPx) {
              ctx.beginPath();
              ctx.arc(es.x, es.y, 7, 0, Math.PI * 2);
              ctx.strokeStyle = theme.warn;
              ctx.setLineDash([2, 2]);
              ctx.stroke();
              ctx.setLineDash([]);
            }
          }
        }
      }
    }
    ctx.restore();
  };

  return {
    handlers,
    drawOverlay,
    cursor,
    status,
    finishLine,
    cancelLine: () => {
      pending.current = [];
      bump((n) => n + 1);
    },
    popLine: () => {
      pending.current = pending.current.slice(0, -1);
      bump((n) => n + 1);
    },
    hasPending: () => pending.current.length > 0,
  };
}
