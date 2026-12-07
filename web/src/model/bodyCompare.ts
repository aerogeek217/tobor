// Comparing a tuned body with its design, in plain words: "bone 3 length
// +14 %", "wheel 2 radius −8 %", "joint 1 torque +10 %". Parts have no
// names, so things are labelled by kind and id.
import type { BodyBudget, BodyStats, PartSpec, RobotSpec } from "../api/types";
import { dist } from "./geometry";

export interface BodyChange {
  /** Stable key, e.g. "part:3:length". */
  key: string;
  /** "bone 3 length", "joint 1 torque", "rangefinder 2 direction". */
  label: string;
  /** Design value and tuned value (radians for a direction). */
  from: number;
  to: number;
  /** "+14 %", "−8 %", "+6°". */
  amount: string;
  /** How big the change is, for ranking: |ln ratio|, or for a direction |turn| / 0.3 rad. */
  size: number;
}

const MINUS = "−";

/** "+14 %" / "−8 %" for a ratio. */
export function percentText(ratio: number): string {
  const p = Math.round((ratio - 1) * 100);
  if (p === 0) return "0 %";
  return `${p > 0 ? "+" : MINUS}${Math.abs(p)} %`;
}

/** "+6°" / "−3°" for a turn in radians. */
export function turnText(rad: number): string {
  const d = Math.round((rad * 180) / Math.PI);
  if (d === 0) return "0°";
  return `${d > 0 ? "+" : MINUS}${Math.abs(d)}°`;
}

export const partWord = (p: PartSpec): string => (p.shape.type === "capsule" ? "bone" : "wheel");

/** Changes smaller than this (|ln ratio|, about half a percent) are not listed. */
const MIN_SIZE = 0.005;

/**
 * Every value that differs between the design and a tuned body, largest
 * first. Things are matched by id; anything missing from either is skipped.
 */
export function compareBodies(design: RobotSpec, body: RobotSpec): BodyChange[] {
  const out: BodyChange[] = [];
  const ratio = (key: string, label: string, from: number, to: number) => {
    if (!(from > 0) || !(to > 0)) return;
    const size = Math.abs(Math.log(to / from));
    if (size < MIN_SIZE) return;
    out.push({ key, label, from, to, amount: percentText(to / from), size });
  };
  const parts = new Map(body.parts.map((p) => [p.id, p]));
  for (const p of design.parts) {
    const q = parts.get(p.id);
    if (!q || q.shape.type !== p.shape.type) continue;
    const w = `${partWord(p)} ${p.id}`;
    if (p.shape.type === "capsule" && q.shape.type === "capsule") {
      ratio(`part:${p.id}:length`, `${w} length`, dist(p.shape.a, p.shape.b), dist(q.shape.a, q.shape.b));
      ratio(`part:${p.id}:radius`, `${w} thickness`, p.shape.radius, q.shape.radius);
    } else {
      ratio(`part:${p.id}:radius`, `${w} radius`, p.shape.radius, q.shape.radius);
    }
    ratio(`part:${p.id}:density`, `${w} density`, p.density, q.density);
  }
  const joints = new Map(body.joints.map((j) => [j.id, j]));
  for (const j of design.joints) {
    const k = joints.get(j.id);
    if (!k) continue;
    const w = `joint ${j.id}`;
    if (j.motor.type !== "passive" && k.motor.type !== "passive") {
      ratio(`joint:${j.id}:torque`, `${w} torque`, j.motor.max_torque, k.motor.max_torque);
      ratio(`joint:${j.id}:speed`, `${w} speed`, j.motor.max_speed, k.motor.max_speed);
    }
    if (j.limits && k.limits) {
      ratio(`joint:${j.id}:swing`, `${w} swing`, j.limits.max - j.limits.min, k.limits.max - k.limits.min);
    }
  }
  const sensors = new Map(body.sensors.map((s) => [s.id, s]));
  for (const s of design.sensors) {
    const t = sensors.get(s.id);
    if (s.type !== "rangefinder" || !t || t.type !== "rangefinder") continue;
    const w = `rangefinder ${s.id}`;
    const turn = Math.atan2(Math.sin(t.angle - s.angle), Math.cos(t.angle - s.angle));
    const size = Math.abs(turn) / 0.3;
    if (Math.abs(turn) >= 0.5 * (Math.PI / 180)) out.push({ key: `sensor:${s.id}:direction`, label: `${w} direction`, from: s.angle, to: t.angle, amount: turnText(turn), size });
    ratio(`sensor:${s.id}:range`, `${w} range`, s.range, t.range);
  }
  return out.sort((a, b) => b.size - a.size || a.key.localeCompare(b.key));
}

export interface StatLine {
  key: "mass" | "width" | "height" | "power";
  label: string;
  design: number;
  body: number;
  unit: string;
  /** The budget's bounds on this number (`min` only for mass). */
  min: number | null;
  max: number;
  /** "+12 %" against the design. */
  amount: string;
}

/** Mass, size and motor power of a body against the design and the budgets. */
export function statLines(design: BodyStats, body: BodyStats, budget: BodyBudget): StatLine[] {
  const line = (key: StatLine["key"], label: string, unit: string, d: number, b: number, min: number | null, max: number): StatLine => ({
    key,
    label,
    design: d,
    body: b,
    unit,
    min,
    max,
    amount: d > 0 ? percentText(b / d) : "",
  });
  return [
    line("mass", "mass", "kg", design.mass, body.mass, design.mass / budget.mass, design.mass * budget.mass),
    line("width", "width", "m", design.width, body.width, null, design.width * budget.size),
    line("height", "height", "m", design.height, body.height, null, design.height * budget.size),
    line("power", "motor power", "W", design.power, body.power, null, design.power * budget.power),
  ];
}

/** Number formatting for the body readouts: 27.3, 0.92, 1 240. */
export function formatAmount(v: number): string {
  const a = Math.abs(v);
  if (a >= 1000) return Math.round(v).toLocaleString("en-US").replace(/,/g, " ");
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}
