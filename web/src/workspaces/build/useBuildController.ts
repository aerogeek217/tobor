// Pointer interaction for the robot editor: tools, direct manipulation and
// the editor overlay (handles, previews, marquee).
import { useEffect, useMemo, useRef, useState } from "react";
import type { Vec2 } from "../../api/types";
import { LIMITS } from "../../api/types";
import type { CanvasHandlers, CanvasPointer } from "../../components/WorldCanvas";
import { useRobotEditor } from "../../state/robotStore";
import { dist, snapV, sub, tidy, tidyV, wrapAngle, snapTo } from "../../model/geometry";
import { DEFAULTS, partsAt, topPartAt } from "../../model/robot";
import * as E from "../../model/robotEdits";
import { worldToScreen, worldTransform, type Viewport } from "../../render/viewport";
import { theme } from "../../render/theme";
import { hitTest, jointRefAngle, keysInBox, selectionHandles, type Hit } from "./hit";

type Drag =
  | { kind: "move"; start: Vec2; moved: boolean }
  | { kind: "handle"; partId: number; handle: E.Handle; linked: boolean }
  | { kind: "limit"; jointId: number; which: "min" | "max" }
  | { kind: "ray"; sensorId: number }
  | { kind: "marquee"; start: Vec2; cur: Vec2; additive: boolean; base: string[] }
  | { kind: "bone"; a: Vec2; b: Vec2; hingeTo: number | null }
  | { kind: "wheel"; c: Vec2; r: number; startScreen: Vec2; hingeTo: number | null }
  | { kind: "rangefinder"; part: number; origin: Vec2; cur: Vec2 };

const st = () => useRobotEditor.getState();
const doc = () => st().history.present;
const SNAP_ANGLE = (5 * Math.PI) / 180;

export function useBuildController() {
  const drag = useRef<Drag | null>(null);
  const cursorWorld = useRef<Vec2 | null>(null);
  const [cursor, setCursor] = useState<string>("default");
  const [status, setStatus] = useState<string | null>(null);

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

  // The canvas can go away in the middle of a drag (T switches to Test drive),
  // and then no pointer-up comes: the drag's gesture ends with the canvas.
  useEffect(
    () => () => {
      if (dragging()) st().endGesture();
      drag.current = null;
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const snapP = (p: Vec2) => (st().snap ? snapV(p, st().snapStep) : tidyV(p));

  const handlers: CanvasHandlers = useMemo(() => {
    const down = ({ world, screen, event }: CanvasPointer) => {
      const s = st();
      const r = doc();
      const shift = event.shiftKey;
      s.set({ jointPicker: null });
      setStatus(null);
      switch (s.tool) {
        case "select": {
          const hit = hitTest(r, s.selection, s.view, world);
          if (hit?.kind === "handle") {
            s.beginGesture();
            drag.current = { kind: "handle", partId: hit.partId, handle: hit.handle, linked: !event.altKey };
          } else if (hit?.kind === "limit") {
            s.beginGesture();
            drag.current = { kind: "limit", jointId: hit.jointId, which: hit.which };
          } else if (hit?.kind === "ray") {
            s.beginGesture();
            drag.current = { kind: "ray", sensorId: hit.sensorId };
          } else if (hit?.kind === "item") {
            if (shift) {
              const has = s.selection.includes(hit.key);
              s.setSelection(has ? s.selection.filter((k) => k !== hit.key) : [...s.selection, hit.key]);
              if (has) return;
            } else if (!s.selection.includes(hit.key)) {
              s.setSelection([hit.key]);
            }
            s.beginGesture();
            drag.current = { kind: "move", start: world, moved: false };
          } else {
            s.beginGesture();
            drag.current = { kind: "marquee", start: world, cur: world, additive: shift, base: shift ? s.selection : [] };
            if (!shift) s.setSelection([]);
          }
          break;
        }
        case "bone": {
          const a = snapP(world);
          const host = s.autoHinge ? topPartAt(r, world, 0) : undefined;
          s.beginGesture();
          drag.current = { kind: "bone", a, b: a, hingeTo: host?.id ?? null };
          break;
        }
        case "wheel": {
          const c = snapP(world);
          const host = s.autoHinge ? topPartAt(r, world, 0) : undefined;
          s.beginGesture();
          drag.current = { kind: "wheel", c, r: s.wheelRadius, startScreen: screen, hingeTo: host?.id ?? null };
          break;
        }
        case "joint": {
          const tol = 2 / s.view.scale;
          const cands = partsAt(r, world, tol).map((p) => p.id);
          const anchor = (() => {
            const sp = snapP(world);
            return partsAt(r, sp, tol).length >= 2 ? sp : tidyV(world);
          })();
          if (cands.length < 2) {
            setStatus("Click where two parts overlap to hinge them.");
          } else if (cands.length === 2) {
            s.apply((d) => {
              const { robot, id } = E.addJoint(d, cands[0], cands[1], anchor);
              queueMicrotask(() => st().setSelection([E.selKey("joint", id)]));
              return robot;
            });
          } else {
            s.set({ jointPicker: { anchor, candidates: cands, screen } });
          }
          break;
        }
        case "sensor": {
          const part = topPartAt(r, world, 2 / s.view.scale);
          if (!part) {
            setStatus("Click on a part to attach the sensor to it.");
            return;
          }
          if (s.sensorKind === "contact") {
            if (r.sensors.some((x) => x.type === "contact" && x.part === part.id)) {
              setStatus(`Part ${part.id} already has a contact sensor.`);
              return;
            }
            s.apply((d) => {
              const { robot, id } = E.addContact(d, part.id);
              queueMicrotask(() => st().setSelection([E.selKey("sensor", id)]));
              return robot;
            });
          } else {
            const origin = tidyV(world);
            s.beginGesture();
            drag.current = { kind: "rangefinder", part: part.id, origin, cur: origin };
          }
          break;
        }
      }
    };

    const move = ({ world, event }: CanvasPointer) => {
      cursorWorld.current = world;
      const s = st();
      const d = dragging();
      if (!d) {
        if (s.tool === "select") {
          const hit = hitTest(doc(), s.selection, s.view, world);
          s.setHover(hit?.kind === "item" ? hit.key : null);
          setCursor(hit ? (hit.kind === "item" ? "move" : "crosshair") : "default");
        } else {
          s.setHover(null);
          setCursor("crosshair");
        }
        return;
      }
      switch (d.kind) {
        case "move": {
          let delta = sub(world, d.start);
          if (s.snap) delta = { x: snapTo(delta.x, s.snapStep), y: snapTo(delta.y, s.snapStep) };
          if (!d.moved && Math.hypot(delta.x, delta.y) * s.view.scale < 2) return;
          d.moved = true;
          s.previewFromBase((base) => E.moveSelection(base, s.selection, delta));
          break;
        }
        case "handle":
          s.previewFromBase((base) => E.dragHandle(base, d.partId, d.handle, d.handle === "radius" ? world : snapP(world), d.linked && !event.altKey));
          break;
        case "limit": {
          const r = s.history.gestureBase ?? doc();
          const j = r.joints.find((x) => x.id === d.jointId);
          if (!j?.limits) return;
          const ref = jointRefAngle(r, j.id);
          let a = wrapAngle(Math.atan2(world.y - j.anchor.y, world.x - j.anchor.x) - ref);
          if (s.snap) a = Math.round(a / SNAP_ANGLE) * SNAP_ANGLE;
          if (d.which === "min" && a > 0) a = a > Math.PI / 2 ? a - 2 * Math.PI : 0;
          if (d.which === "max" && a < 0) a = a < -Math.PI / 2 ? a + 2 * Math.PI : 0;
          const limits = E.clampLimits({ ...j.limits, [d.which]: a });
          s.previewFromBase((base) => E.updateJoint(base, d.jointId, (jj) => ({ ...jj, limits })));
          break;
        }
        case "ray": {
          s.previewFromBase((base) =>
            E.updateSensor(base, d.sensorId, (sn) => {
              if (sn.type !== "rangefinder") return sn;
              let angle = Math.atan2(world.y - sn.origin.y, world.x - sn.origin.x);
              if (s.snap) angle = Math.round(angle / SNAP_ANGLE) * SNAP_ANGLE;
              const range = Math.min(LIMITS.MAX_RANGE, Math.max(0.05, tidy(dist(world, sn.origin))));
              return { ...sn, angle: tidy(wrapAngle(angle)), range };
            }),
          );
          break;
        }
        case "marquee": {
          d.cur = world;
          const keys = keysInBox(doc(), d.start, d.cur);
          s.setSelection([...new Set([...d.base, ...keys])]);
          break;
        }
        case "bone":
          d.b = snapP(world);
          break;
        case "wheel": {
          const sp = worldToScreen(s.view, world);
          if (Math.hypot(sp.x - d.startScreen.x, sp.y - d.startScreen.y) > 4) {
            const r = dist(world, d.c);
            d.r = Math.max(LIMITS.MIN_RADIUS, s.snap ? Math.max(s.snapStep / 2, snapTo(r, s.snapStep / 2)) : tidy(r));
          }
          break;
        }
        case "rangefinder":
          d.cur = world;
          break;
      }
    };

    const up = () => {
      const s = st();
      const d = dragging();
      drag.current = null;
      if (!d) return;
      switch (d.kind) {
        case "bone": {
          if (dist(d.a, d.b) < 1e-3) {
            setStatus("Drag to draw a bone.");
            break;
          }
          s.apply((r) => {
            const res = E.addCapsule(r, d.a, d.b, s.boneRadius);
            let robot = res.robot;
            const sel = [E.selKey("part", res.id)];
            if (d.hingeTo !== null) robot = E.addJoint(robot, d.hingeTo, res.id, d.a).robot;
            queueMicrotask(() => st().setSelection(sel));
            return robot;
          });
          break;
        }
        case "wheel":
          s.apply((r) => {
            const res = E.addCircle(r, d.c, d.r);
            let robot = res.robot;
            if (d.hingeTo !== null) robot = E.addJoint(robot, d.hingeTo, res.id, d.c).robot;
            queueMicrotask(() => st().setSelection([E.selKey("part", res.id)]));
            return robot;
          });
          break;
        case "rangefinder": {
          const len = dist(d.origin, d.cur);
          const tiny = len * s.view.scale < 6;
          let angle = tiny ? 0 : Math.atan2(d.cur.y - d.origin.y, d.cur.x - d.origin.x);
          if (s.snap) angle = Math.round(angle / SNAP_ANGLE) * SNAP_ANGLE;
          s.apply((r) => {
            const { robot, id } = E.addRangefinder(r, d.part, d.origin, angle, tiny ? DEFAULTS.range : len);
            queueMicrotask(() => st().setSelection([E.selKey("sensor", id)]));
            return robot;
          });
          break;
        }
        case "move":
        case "handle":
        case "limit":
        case "ray":
        case "marquee":
          break;
      }
      s.endGesture();
    };

    return {
      down,
      move,
      up,
      leave: () => {
        cursorWorld.current = null;
        st().setHover(null);
      },
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /** Editor overlay drawn on top of the robot. */
  const drawOverlay = (ctx: CanvasRenderingContext2D, view: Viewport) => {
    const s = st();
    const r = doc();
    const px = 1 / view.scale;
    ctx.save();
    ctx.setTransform(...worldTransform(view));
    ctx.lineCap = "round";
    // Handles.
    for (const h of selectionHandles(r, s.selection, view)) {
      if (h.kind === "item") continue;
      ctx.beginPath();
      // Square handles move bone ends; round ones set a radius (thickness).
      if (h.kind === "handle" && h.handle !== "radius") ctx.rect(h.at.x - 4 * px, h.at.y - 4 * px, 8 * px, 8 * px);
      else ctx.arc(h.at.x, h.at.y, 4.5 * px, 0, Math.PI * 2);
      ctx.fillStyle = theme.bg;
      ctx.fill();
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.5 * px;
      ctx.stroke();
    }
    const d = dragging();
    if (d?.kind === "bone") {
      ctx.beginPath();
      ctx.moveTo(d.a.x, d.a.y);
      ctx.lineTo(d.b.x, d.b.y);
      ctx.strokeStyle = "rgba(255,138,61,0.35)";
      ctx.lineWidth = s.boneRadius * 2;
      ctx.stroke();
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.5 * px;
      ctx.stroke();
      ctx.font = `${11 * px}px ${theme.font}`;
      label(ctx, view, d.b, `${dist(d.a, d.b).toFixed(2)} m`);
      if (d.hingeTo !== null) hingeMark(ctx, d.a, px);
    } else if (d?.kind === "wheel") {
      ctx.beginPath();
      ctx.arc(d.c.x, d.c.y, d.r, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,138,61,0.18)";
      ctx.fill();
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1.5 * px;
      ctx.stroke();
      label(ctx, view, { x: d.c.x + d.r, y: d.c.y }, `r ${d.r.toFixed(2)} m`);
      if (d.hingeTo !== null) hingeMark(ctx, d.c, px);
    } else if (d?.kind === "rangefinder") {
      ctx.beginPath();
      ctx.moveTo(d.origin.x, d.origin.y);
      ctx.lineTo(d.cur.x, d.cur.y);
      ctx.setLineDash([4 * px, 4 * px]);
      ctx.strokeStyle = theme.cool;
      ctx.lineWidth = 1.5 * px;
      ctx.stroke();
      ctx.setLineDash([]);
      label(ctx, view, d.cur, `${dist(d.origin, d.cur).toFixed(2)} m`);
    } else if (d?.kind === "marquee") {
      ctx.beginPath();
      ctx.rect(d.start.x, d.start.y, d.cur.x - d.start.x, d.cur.y - d.start.y);
      ctx.fillStyle = "rgba(255,138,61,0.06)";
      ctx.fill();
      ctx.setLineDash([4 * px, 3 * px]);
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1 * px;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Snap cursor for creation tools.
    const c = cursorWorld.current;
    if (c && s.tool !== "select" && !d) {
      const p = s.tool === "bone" || s.tool === "wheel" ? snapP(c) : c;
      ctx.beginPath();
      ctx.moveTo(p.x - 6 * px, p.y);
      ctx.lineTo(p.x + 6 * px, p.y);
      ctx.moveTo(p.x, p.y - 6 * px);
      ctx.lineTo(p.x, p.y + 6 * px);
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1 * px;
      ctx.stroke();
      if (s.tool === "wheel") {
        ctx.beginPath();
        ctx.arc(p.x, p.y, s.wheelRadius, 0, Math.PI * 2);
        ctx.setLineDash([3 * px, 3 * px]);
        ctx.strokeStyle = "rgba(255,138,61,0.5)";
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if ((s.tool === "bone" || s.tool === "wheel") && s.autoHinge && topPartAt(r, c, 0)) hingeMark(ctx, p, px);
    }
    ctx.restore();
  };

  return { handlers, drawOverlay, cursor, status, cursorWorld };
}

function hingeMark(ctx: CanvasRenderingContext2D, p: Vec2, px: number) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, 7 * px, 0, Math.PI * 2);
  ctx.strokeStyle = theme.warn;
  ctx.lineWidth = 1.5 * px;
  ctx.setLineDash([2 * px, 2 * px]);
  ctx.stroke();
  ctx.setLineDash([]);
}

/** Small screen-space text label next to a world point. */
function label(ctx: CanvasRenderingContext2D, view: Viewport, p: Vec2, text: string) {
  const s = worldToScreen(view, p);
  ctx.save();
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  ctx.font = `11px ${theme.font}`;
  ctx.fillStyle = theme.accent;
  ctx.textBaseline = "bottom";
  ctx.fillText(text, s.x + 10, s.y - 6);
  ctx.restore();
}

export type { Hit };
