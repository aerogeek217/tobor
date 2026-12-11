// Pure course renderer. Terrain lines that are x-monotonic are drawn as solid
// ground (filled below, hatched); any other line is drawn as a thick stroke.
// Flags are drawn at a constant screen size.
import { TERRAIN_HALF_THICKNESS, type CourseSpec, type Vec2 } from "../api/types";
import { isXMonotonic } from "../model/geometry";
import { worldToScreen, type Viewport } from "./viewport";
import { theme } from "./theme";
import { drawMovers, type DrawMoversOptions } from "./drawMovers";
import type { Look } from "./drawRobot";
import { drawCourseFriendly } from "./friendlyCourse";

export interface DrawCourseOptions {
  view: Viewport;
  /** Default "precise". "friendly": render/friendlyCourse.ts (no editor extras). */
  look?: Look;
  showFlags?: boolean;
  showGoalRadius?: boolean;
  alpha?: number;
  /** Draw terrain points as handles (editor). */
  showPoints?: boolean;
  /** "line:index" keys of selected points. */
  selectedPoints?: ReadonlySet<string>;
  hoverPoint?: string | null;
  /** Index of a line to emphasise. */
  hoverLine?: number | null;
  /** Emphasise start / goal (selected or hovered). */
  activeFlag?: "start" | "goal" | null;
  /** Draw the moving parts (default true). */
  showMovers?: boolean;
  /**
   * The moving parts' transforms from a trajectory (`x, y, angle` per part);
   * null or missing: drawn as placed.
   */
  moverPose?: ArrayLike<number> | null;
  /** The transforms come from a mirrored run (protocol.rs). */
  moversMirrored?: boolean;
  /** Editor extras for the moving parts. */
  movers?: Omit<DrawMoversOptions, "view" | "pose" | "mirrored" | "alpha">;
}

let hatchCache: { dpr: number; pattern: CanvasPattern | null } | null = null;

function hatch(ctx: CanvasRenderingContext2D, dpr: number): CanvasPattern | string {
  if (hatchCache && hatchCache.dpr === dpr && hatchCache.pattern) return hatchCache.pattern;
  if (typeof document === "undefined") return theme.groundFill;
  const size = Math.round(10 * dpr);
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d")!;
  g.fillStyle = theme.groundFill;
  g.fillRect(0, 0, size, size);
  g.strokeStyle = theme.groundHatch;
  g.lineWidth = Math.max(1, dpr * 0.8);
  g.beginPath();
  g.moveTo(-1, size + 1);
  g.lineTo(size + 1, -1);
  g.stroke();
  const pattern = ctx.createPattern(c, "repeat");
  hatchCache = { dpr, pattern };
  return pattern ?? theme.groundFill;
}

export function drawCourse(ctx: CanvasRenderingContext2D, course: CourseSpec, opts: DrawCourseOptions): void {
  if (opts.look === "friendly") {
    drawCourseFriendly(ctx, course, opts);
    return;
  }
  const v = opts.view;
  ctx.save();
  ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  ctx.globalAlpha = opts.alpha ?? 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const S = (p: Vec2) => worldToScreen(v, p);
  const bottom = v.height + 10;
  // Terrain is physically a ribbon around each line; draw it at its true
  // thickness so robots rest on its edge instead of hovering above the line.
  const ribbon = 2 * TERRAIN_HALF_THICKNESS * v.scale;

  // Goal radius first, under everything.
  if (opts.showFlags !== false && opts.showGoalRadius !== false) {
    const g = S(course.goal);
    const r = course.goal_radius * v.scale;
    ctx.beginPath();
    ctx.arc(g.x, g.y, r, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,138,61,0.07)";
    ctx.fill();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = opts.activeFlag === "goal" ? theme.accent : "rgba(255,138,61,0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Fill every ground line first so no fill hides another line's stroke.
  const fill = hatch(ctx, v.dpr);
  ctx.fillStyle = fill;
  for (const pl of course.terrain) {
    if (pl.points.length < 2 || !isXMonotonic(pl.points)) continue;
    const pts = pl.points.map(S);
    ctx.beginPath();
    ctx.moveTo(pts[0].x, bottom);
    for (const p of pts) ctx.lineTo(p.x, p.y);
    ctx.lineTo(pts[pts.length - 1].x, bottom);
    ctx.closePath();
    ctx.fill();
  }

  // Below ~3 px the ribbon is just a line. Above that it is drawn as what it
  // is: a solid band of the true thickness around the authored line, with a
  // crisp edge at the physical surface (where robots and rays meet it).
  const outlined = ribbon >= 3;
  const EDGE = 1.5;
  const path = (pts: Vec2[]) => {
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (const p of pts) ctx.lineTo(p.x, p.y);
  };
  // Ground lines first (they refill the ground below them), then free lines,
  // then every point handle, so nothing hides another line's edge or handles.
  const order = course.terrain.map((pl, li) => ({ pl, li, ground: isXMonotonic(pl.points) })).sort((x, y) => Number(y.ground) - Number(x.ground));
  order.forEach(({ pl, li, ground }) => {
    const pts = pl.points.map(S);
    if (pts.length < 2) return;
    const hover = opts.hoverLine === li;
    const edgeColor = hover ? theme.accent : ground ? theme.groundLine : theme.freeLine;
    if (!ground) {
      // Free-standing lines get a soft halo so they read at any zoom.
      path(pts);
      ctx.strokeStyle = "rgba(196,208,216,0.18)";
      ctx.lineWidth = Math.max(3.5, ribbon) + 5.5;
      ctx.stroke();
    }
    if (outlined) {
      path(pts);
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = ribbon;
      ctx.stroke();
      path(pts);
      ctx.strokeStyle = fill;
      ctx.lineWidth = Math.max(0, ribbon - 2 * EDGE);
      ctx.stroke();
      if (ground) {
        // Solid ground below: hide the ribbon's underside so only the
        // walkable top edge shows.
        ctx.beginPath();
        ctx.moveTo(pts[0].x, bottom);
        for (const p of pts) ctx.lineTo(p.x, p.y);
        ctx.lineTo(pts[pts.length - 1].x, bottom);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (opts.showPoints || ribbon >= 10) {
        // The authored centre line (what the points edit), faintly.
        path(pts);
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(196,208,216,0.35)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    } else {
      path(pts);
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = ground ? Math.max(2, ribbon) : Math.max(3.5, ribbon);
      ctx.stroke();
    }
    if (ground) {
      // Short drop lines at the open ends, so ledges read as solid.
      ctx.beginPath();
      for (const p of [pts[0], pts[pts.length - 1]]) {
        ctx.moveTo(p.x, p.y + ribbon / 2);
        ctx.lineTo(p.x, Math.min(bottom, p.y + ribbon / 2 + 40));
      }
      ctx.strokeStyle = "rgba(196,208,216,0.25)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  });

  if (opts.showPoints) {
    course.terrain.forEach((pl, li) => {
      pl.points.map(S).forEach((p, i) => {
        const key = `${li}:${i}`;
        const sel = opts.selectedPoints?.has(key);
        const hov = opts.hoverPoint === key;
        ctx.beginPath();
        ctx.rect(p.x - (sel || hov ? 4 : 3), p.y - (sel || hov ? 4 : 3), sel || hov ? 8 : 6, sel || hov ? 8 : 6);
        ctx.fillStyle = sel ? theme.accent : theme.bg;
        ctx.fill();
        ctx.strokeStyle = sel || hov ? theme.accent : theme.inkSoft;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      });
    });
  }

  if (opts.showMovers !== false && course.movers?.length) {
    drawMovers(ctx, course.movers, { view: v, pose: opts.moverPose, mirrored: opts.moversMirrored, alpha: opts.alpha, ...opts.movers });
  }

  if (opts.showFlags !== false) {
    drawFlag(ctx, S(course.start), "start", opts.activeFlag === "start");
    drawFlag(ctx, S(course.goal), "goal", opts.activeFlag === "goal");
  }
  ctx.restore();
}

/** A flag at screen point p (CSS pixels, identity·dpr transform expected). */
export function drawFlag(ctx: CanvasRenderingContext2D, p: Vec2, kind: "start" | "goal", active = false): void {
  const h = 34;
  ctx.save();
  ctx.lineCap = "butt";
  // Pole.
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineTo(p.x, p.y - h);
  ctx.strokeStyle = active ? theme.accent : theme.ink;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  // Base.
  ctx.beginPath();
  ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
  ctx.fillStyle = active ? theme.accent : theme.ink;
  ctx.fill();
  if (kind === "start") {
    ctx.beginPath();
    ctx.moveTo(p.x, p.y - h);
    ctx.lineTo(p.x + 16, p.y - h + 6);
    ctx.lineTo(p.x, p.y - h + 12);
    ctx.closePath();
    ctx.fillStyle = active ? theme.accent : theme.ink;
    ctx.fill();
  } else {
    // Chequered goal flag.
    const w = 18;
    const fh = 12;
    const c = 3;
    for (let i = 0; i < w / c; i++) {
      for (let j = 0; j < fh / c; j++) {
        ctx.fillStyle = (i + j) % 2 === 0 ? theme.accent : theme.bg;
        ctx.fillRect(p.x + i * c, p.y - h + j * c, c, c);
      }
    }
    ctx.strokeStyle = theme.accent;
    ctx.lineWidth = 1;
    ctx.strokeRect(p.x + 0.5, p.y - h + 0.5, w, fh);
  }
  ctx.font = `10px ${theme.font}`;
  ctx.fillStyle = active ? theme.accent : theme.inkSoft;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(kind.toUpperCase(), p.x + 6, p.y - h - 8);
  ctx.restore();
}
