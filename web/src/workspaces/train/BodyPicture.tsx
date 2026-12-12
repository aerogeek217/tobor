// A small still picture of a robot in its rest pose: in the settings dialog
// (click a part, joint or rangefinder to lock it; locked ones are grey and
// dashed) and in the body summary (the design as an outline under the tuned
// body). Both robots stand on the same ground line, centred.
import { useEffect, useRef, useState } from "react";
import type { RobotSpec, Vec2 } from "../../api/types";
import { drawRobot, shapePath, contactGlyphPoint, type Look } from "../../render/drawRobot";
import { fitBox, makeViewport, screenToWorld, worldTransform, type Viewport } from "../../render/viewport";
import { theme } from "../../render/theme";
import { robotBounds, topPartAt } from "../../model/robot";
import { hitTest } from "../build/hit";

export interface Locks {
  parts: ReadonlySet<number>;
  joints: ReadonlySet<number>;
  sensors: ReadonlySet<number>;
}

/** Translation that stands a robot's rest pose on y = 0, centred on x = 0. */
export function standOffset(r: RobotSpec): Vec2 {
  const b = robotBounds(r);
  if (!Number.isFinite(b.minX)) return { x: 0, y: 0 };
  return { x: -(b.minX + b.maxX) / 2, y: -b.minY };
}

export function poseFor(r: RobotSpec, o: Vec2): Float32Array {
  const p = new Float32Array(r.parts.length * 3);
  for (let i = 0; i < r.parts.length; i++) {
    p[3 * i] = o.x;
    p[3 * i + 1] = o.y;
  }
  return p;
}

const LOCKED_FILL = "rgba(93, 108, 118, 0.9)";
const LOCKED_LINE = "#9fb0bb";

export function BodyPicture({
  robot,
  under,
  locks,
  highlight,
  onPick,
  height = 150,
  pad = 14,
  sharp = 1,
  label,
  rays = false,
  look = "precise",
}: {
  /** "friendly" for small pictures beside the arena (the bodies of a search); the forms keep the precise look. */
  look?: Look;
  robot: RobotSpec;
  /** Drawn first, as an outline (the design under a tuned body). */
  under?: RobotSpec;
  locks?: Locks;
  /** Keys like "part:3" drawn as selected (e.g. a hovered mirror pair). */
  highlight?: ReadonlySet<string>;
  /** Click on a part, joint or rangefinder of `robot`: its key ("part:3"). */
  onPick?(key: string): void;
  height?: number;
  /** Margin around the robot, px (less for a small picture). */
  pad?: number;
  /** Drawn this many times finer than shown, for a picture that is shown enlarged (the family tree zooms). */
  sharp?: number;
  label?: string;
  /** Draw rangefinder rays at full range. */
  rays?: boolean;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 300, h: height, dpr: 1 });
  const [hover, setHover] = useState<string | null>(null);

  useEffect(() => {
    const el = wrap.current!;
    // The size it is laid out at: a picture inside a zoomed view (the family tree) keeps it.
    const ro = new ResizeObserver(() => {
      setSize({ w: Math.max(1, el.clientWidth), h: Math.max(1, el.clientHeight), dpr: (window.devicePixelRatio || 1) * sharp });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [sharp]);

  const off = standOffset(robot);
  const offUnder = under ? standOffset(under) : null;
  const view: Viewport = (() => {
    const b = robotBounds(robot);
    const box = Number.isFinite(b.minX) ? { minX: b.minX + off.x, maxX: b.maxX + off.x, minY: b.minY + off.y, maxY: b.maxY + off.y } : { minX: -0.5, maxX: 0.5, minY: 0, maxY: 1 };
    if (under && offUnder) {
      const u = robotBounds(under);
      if (Number.isFinite(u.minX)) {
        box.minX = Math.min(box.minX, u.minX + offUnder.x);
        box.maxX = Math.max(box.maxX, u.maxX + offUnder.x);
        box.minY = Math.min(box.minY, u.minY + offUnder.y);
        box.maxY = Math.max(box.maxY, u.maxY + offUnder.y);
      }
    }
    return fitBox(makeViewport({ width: size.w, height: size.h, dpr: size.dpr }), box, pad);
  })();

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    c.width = Math.round(size.w * size.dpr);
    c.height = Math.round(size.h * size.dpr);
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    const px = 1 / view.scale;
    // Ground line.
    ctx.save();
    ctx.setTransform(...worldTransform(view));
    ctx.beginPath();
    ctx.moveTo(view.cx - view.width / view.scale, 0);
    ctx.lineTo(view.cx + view.width / view.scale, 0);
    ctx.strokeStyle = theme.gridAxis;
    ctx.lineWidth = px;
    ctx.stroke();
    ctx.restore();

    if (under && offUnder) {
      ctx.save();
      ctx.setTransform(...worldTransform(view));
      ctx.translate(offUnder.x, offUnder.y);
      ctx.setLineDash([4 * px, 3 * px]);
      ctx.strokeStyle = theme.cool;
      ctx.lineWidth = 1.25 * px;
      for (const p of under.parts) {
        ctx.beginPath();
        shapePath(ctx, p.shape);
        ctx.stroke();
      }
      ctx.restore();
    }

    const sel = new Set(highlight ?? []);
    if (hover) sel.add(hover);
    drawRobot(ctx, robot, poseFor(robot, off), { view, look, minPartPx: look === "friendly" ? Math.min(3.5, Math.max(1.6, size.h / 15)) : undefined, showLimits: false, showRays: rays, selected: sel, alpha: under ? 0.92 : 1 });

    if (locks) {
      ctx.save();
      ctx.setTransform(...worldTransform(view));
      ctx.translate(off.x, off.y);
      for (const p of robot.parts) {
        if (!locks.parts.has(p.id)) continue;
        ctx.beginPath();
        shapePath(ctx, p.shape);
        ctx.fillStyle = LOCKED_FILL;
        ctx.fill();
        ctx.setLineDash([3 * px, 2 * px]);
        ctx.strokeStyle = LOCKED_LINE;
        ctx.lineWidth = 1.5 * px;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      const lockMark = (at: Vec2) => {
        const r = 6 * px;
        ctx.beginPath();
        ctx.arc(at.x, at.y, r, 0, Math.PI * 2);
        ctx.fillStyle = LOCKED_FILL;
        ctx.fill();
        ctx.strokeStyle = LOCKED_LINE;
        ctx.lineWidth = 1.5 * px;
        ctx.stroke();
        // A small padlock: body and shackle.
        ctx.fillStyle = theme.bg;
        ctx.fillRect(at.x - 2.5 * px, at.y - 2.5 * px, 5 * px, 3.5 * px);
        ctx.beginPath();
        ctx.arc(at.x, at.y + 1 * px, 1.8 * px, 0, Math.PI);
        ctx.strokeStyle = theme.bg;
        ctx.lineWidth = 1.2 * px;
        ctx.stroke();
      };
      for (const j of robot.joints) if (locks.joints.has(j.id)) lockMark(j.anchor);
      for (const s of robot.sensors) {
        if (!locks.sensors.has(s.id)) continue;
        if (s.type === "rangefinder") lockMark(s.origin);
        else {
          const part = robot.parts.find((p) => p.id === s.part);
          if (part) lockMark(contactGlyphPoint(part.shape));
        }
      }
      ctx.restore();
    }
  });

  /** What a pointer at `screen` would lock: rangefinders, joints, then parts. */
  const pick = (screen: Vec2): string | null => {
    const w = screenToWorld(view, screen);
    const p = { x: w.x - off.x, y: w.y - off.y };
    const hit = hitTest(robot, [], view, p);
    if (!hit || hit.kind !== "item") return null;
    if (hit.key.startsWith("sensor:")) {
      const s = robot.sensors.find((x) => `sensor:${x.id}` === hit.key);
      // A contact sensor has nothing to tune: pick the part under it instead.
      if (s && s.type !== "rangefinder") {
        const part = topPartAt(robot, p, 3 / view.scale);
        return part ? `part:${part.id}` : null;
      }
    }
    return hit.key;
  };
  const at = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  return (
    <div className={`body-pic${onPick ? " pickable" : ""}`} ref={wrap} style={{ height }} aria-label={label} role={label ? "img" : undefined}>
      <canvas
        ref={canvas}
        style={{ width: "100%", height: "100%", cursor: onPick && hover ? "pointer" : undefined }}
        onPointerMove={onPick ? (e) => setHover(pick(at(e))) : undefined}
        onPointerLeave={onPick ? () => setHover(null) : undefined}
        onClick={
          onPick
            ? (e) => {
                const r = canvas.current!.getBoundingClientRect();
                const k = pick({ x: e.clientX - r.left, y: e.clientY - r.top });
                if (k) onPick(k);
              }
            : undefined
        }
      />
    </div>
  );
}
