// The body summary of a brain that tuned its body: the design and the tuned
// body drawn over each other, mass, size and motor power against the design
// and the limits, the largest changes in plain words, how far the body moved
// over the generations, and "Save this body as a new robot".
import { useMemo } from "react";
import type { BodyStats, RunDetail } from "../../api/types";
import { Section } from "../../components/fields";
import { InfoTip, Tip } from "../../components/Tip";
import { openRobotCopy } from "../../state/library";
import { bodyStats } from "../../model/body";
import { compareBodies, formatAmount, statLines, type StatLine } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { shownBody } from "./bodies";
import { useArena } from "./arenaStore";

const MAX_CHANGES = 6;

export function limitText(l: StatLine): string {
  if (l.min !== null) return `between ${formatAmount(l.min)} and ${formatAmount(l.max)} ${l.unit}`;
  return `at most ${formatAmount(l.max)} ${l.unit}`;
}

export function BodySection({ run }: { run: RunDetail }) {
  const replay = useArena((s) => s.replay);
  const shown = shownBody(run, replay?.header ?? null);
  const tuning = run.config.body;
  const design = useMemo(() => bodyStats(run.robot), [run.robot]);
  const body = shown?.body ?? null;
  const stats = useMemo(() => (body ? bodyStats(body) : null), [body]);
  const changes = useMemo(() => (body ? compareBodies(run.robot, body) : []), [run.robot, body]);
  if (!run.summary.tunes_body && !run.body) return null;

  const where = shown ? (shown.generation !== null ? `generation ${shown.generation}` : "newest") : null;
  return (
    <Section
      title={
        <>
          Tuned body
          <InfoTip text="This brain's training also tuned the robot's proportions. The design it started from is the dashed outline; the tuned body is drawn over it. When a replay is on screen this is the best brain's body at the generation replayed; otherwise the newest best brain's." />
        </>
      }
      collapsible
      right={where ? <span className="fps">{where}</span> : null}
    >
      {!body || !stats ? (
        <p className="note" style={{ marginTop: 0 }}>
          No tuned body yet.
        </p>
      ) : (
        <>
          <BodyPicture robot={body} under={run.robot} height={130} rays label="The tuned body drawn over the design" />
          <div className="body-legend">
            <span>
              <i className="sw design" /> design
            </span>
            <span>
              <i className="sw tuned" /> tuned
            </span>
          </div>
          <div className="body-stats">
            {(tuning ? statLines(design, stats, tuning.budget) : []).map((l) => (
              <Tip key={l.key} text={`Design ${formatAmount(l.design)} ${l.unit}; the limit is ${limitText(l)}`}>
                <div className="body-stat" tabIndex={0}>
                  <span className="label">{l.label}</span>
                  <span className="mono">
                    {formatAmount(l.body)} {l.unit}
                  </span>
                  <span className={`mono amt${l.amount.startsWith("+") ? " up" : l.amount.startsWith("−") ? " down" : ""}`}>{l.amount}</span>
                  <BudgetMeter line={l} />
                </div>
              </Tip>
            ))}
          </div>
          <div className="body-changes">
            <span className="label">largest changes</span>
            {changes.length === 0 ? (
              <p className="note" style={{ margin: "2px 0 0" }}>
                Still exactly as designed.
              </p>
            ) : (
              <ul>
                {changes.slice(0, MAX_CHANGES).map((c) => (
                  <li key={c.key}>
                    <span>{c.label}</span>
                    <b className={`mono${c.amount.startsWith("−") ? " down" : " up"}`}>{c.amount}</b>
                  </li>
                ))}
              </ul>
            )}
            {changes.length > MAX_CHANGES && <p className="note" style={{ margin: "2px 0 0" }}>and {changes.length - MAX_CHANGES} smaller changes</p>}
          </div>
          <ChangeOverTime run={run} />
          <Tip text="Open this body as a new, unsaved robot in Robots, named after the design. The trained brain stays with this training run; the new robot starts untrained.">
            <button className="btn small block" style={{ marginTop: 10 }} onClick={() => openRobotCopy(body, `${run.robot.name} (tuned)`)}>
              Save this body as a new robot
            </button>
          </Tip>
        </>
      )}
    </Section>
  );
}

/**
 * Where a number sits: the design's value is the tick, the limit the end of
 * the track (for mass, both ends), the tuned value the dot.
 */
export function BudgetMeter({ line }: { line: StatLine }) {
  const lo = line.min ?? Math.min(line.design, line.body) * 0.8;
  const hi = Math.max(line.max, line.body);
  const span = hi - lo || 1;
  const x = (v: number) => `${Math.max(0, Math.min(100, ((v - lo) / span) * 100))}%`;
  return (
    <span className="budget-meter" aria-hidden>
      <i className="design" style={{ left: x(line.design) }} />
      <i className="limit" style={{ left: x(line.max) }} />
      <b style={{ left: x(line.body) }} />
    </span>
  );
}

/** How far the best brain's body had moved from the design at each evaluation (0 = design, 1 = every value at its limit). */
function ChangeOverTime({ run }: { run: RunDetail }) {
  const pts = run.evals.filter((e): e is typeof e & { body: BodyStats } => e.body !== null && e.body !== undefined);
  if (pts.length < 2) return null;
  const W = 220;
  const H = 36;
  const g0 = pts[0].generation;
  const g1 = pts[pts.length - 1].generation || 1;
  const maxC = Math.max(0.2, ...pts.map((p) => p.body.change));
  const xs = (g: number) => ((g - g0) / Math.max(1, g1 - g0)) * W;
  const ys = (c: number) => H - 2 - (c / maxC) * (H - 4);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${xs(p.generation).toFixed(1)},${ys(p.body.change).toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1].body.change;
  return (
    <div className="body-trend">
      <span className="label">
        moved from the design <b className="mono">{Math.round(last * 100)} %</b>
        <InfoTip text="How far the best brain's body had moved from the design at each test, over the generations: 0 % is the design, 100 % would be every value at the edge of what it may move." />
      </span>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="body-spark">
        <path d={d} fill="none" stroke="var(--accent)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
    </div>
  );
}

