// Live training charts on a shared generation axis with linked hover:
// generalisation (the headline: seen vs never-seen completion), fitness, and
// curriculum difficulty. Canvas-drawn, decimated for long runs.
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { EvalStats, RunDetail } from "../../api/types";
import { bandRuns, type BandPoint } from "./tries";
import { theme } from "../../render/theme";
import { InfoTip } from "../../components/Tip";
import { decimate, generationDomain, generationTicks, linearScale, markNear, nearestIndex, niceTicks, paddedExtent, settingsChangedText } from "./chartMath";
import { headlineValidation, latestGen, pct } from "./runModel";
import { trainStore, useTrain } from "./trainStore";
import { learnerWords } from "./learnerWords";

/** Validated categorical slots (dark surface): seen / never-seen validation / never-seen test. */
export const SERIES = {
  seen: "#f2c14e",
  validation: "#62c6e3",
  test: "#9a74e8",
  context: "#5d6c76",
};

export interface Series {
  key: string;
  label: string;
  color: string;
  dash?: number[];
  width?: number;
  /** Draw dots at points (sparse series). */
  markers?: boolean;
  /** Faint raw line under the main one (noisy series). */
  faint?: boolean;
  n: number;
  x(i: number): number;
  y(i: number): number;
  format(v: number): string;
  /** Hide from the tooltip / legend. */
  hidden?: boolean;
  /** Step line (value holds until the next point). */
  step?: boolean;
  /**
   * A shaded band behind the line (several tries: from "finished every
   * time" to "finished at least once"), in runs of consecutive points.
   */
  band?: BandPoint[][];
}

/** The band's values at point `i` of a series, or null where it has none. */
export function bandAt(band: BandPoint[][] | undefined, i: number): BandPoint | null {
  if (!band) return null;
  for (const run of band) for (const p of run) if (p.i === i) return p;
  return null;
}

interface ChartProps {
  title: ReactNode;
  subtitle?: ReactNode;
  right?: ReactNode;
  series: Series[];
  xDomain: [number, number];
  yDomain: [number, number];
  yTicks: number[];
  yFormat(v: number): string;
  /** Redraw key (run version). */
  version: number;
  onPick?(generation: number): void;
  empty?: ReactNode;
  /** Plot only: no title row or legend (inside a Lab panel, whose header names it). */
  bare?: boolean;
  /** Where the settings changed (`RunDetail::config_changes`): a thin dashed line each, explained on hover. */
  marks?: readonly number[];
}

const PAD = { l: 34, r: 10, t: 6, b: 18 };

export function LineChart(p: ChartProps) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 300, h: 140, dpr: 1 });
  const hoverGen = useTrain((s) => s.hoverGen);
  const [mine, setMine] = useState(false);

  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      setSize({ w: Math.max(50, Math.round(r.width)), h: Math.max(40, Math.round(r.height)), dpr: window.devicePixelRatio || 1 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const xs = useMemo(() => linearScale(p.xDomain, [PAD.l, size.w - PAD.r]), [p.xDomain, size.w]);
  const ys = useMemo(() => linearScale(p.yDomain, [size.h - PAD.b, PAD.t]), [p.yDomain, size.h]);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    c.width = Math.round(size.w * size.dpr);
    c.height = Math.round(size.h * size.dpr);
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    ctx.font = `10px ${theme.font}`;

    // Grid + y labels.
    ctx.strokeStyle = "rgba(140,180,205,0.08)";
    ctx.lineWidth = 1;
    ctx.fillStyle = theme.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of p.yTicks) {
      const y = Math.round(ys(t)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(PAD.l, y);
      ctx.lineTo(size.w - PAD.r, y);
      ctx.stroke();
      ctx.fillText(p.yFormat(t), PAD.l - 5, y);
    }
    // x labels.
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const g of generationTicks(p.xDomain[0], p.xDomain[1], Math.max(2, Math.floor(size.w / 70)))) {
      const x = xs(g);
      if (x < PAD.l - 1 || x > size.w - PAD.r + 1) continue;
      ctx.fillText(String(g), x, size.h - PAD.b + 4);
    }
    // Baseline.
    ctx.strokeStyle = "rgba(160,200,225,0.22)";
    ctx.beginPath();
    ctx.moveTo(PAD.l, Math.round(size.h - PAD.b) + 0.5);
    ctx.lineTo(size.w - PAD.r, Math.round(size.h - PAD.b) + 0.5);
    ctx.stroke();

    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.l, 0, size.w - PAD.l - PAD.r, size.h);
    ctx.clip();
    const plotW = size.w - PAD.l - PAD.r;
    // Bands first, behind every line.
    for (const s of p.series) {
      if (!s.band) continue;
      ctx.fillStyle = s.color;
      ctx.globalAlpha = 0.18;
      for (const run of s.band) {
        if (run.length === 1) {
          const q = run[0];
          const x = xs(q.x);
          ctx.fillRect(x - 2.5, ys(q.hi), 5, Math.max(1, ys(q.lo) - ys(q.hi)));
          continue;
        }
        ctx.beginPath();
        run.forEach((q, k) => (k === 0 ? ctx.moveTo(xs(q.x), ys(q.hi)) : ctx.lineTo(xs(q.x), ys(q.hi))));
        for (let k = run.length - 1; k >= 0; k--) ctx.lineTo(xs(run[k].x), ys(run[k].lo));
        ctx.closePath();
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    for (const s of p.series) {
      if (s.n === 0) continue;
      const idx = decimate(s.n, s.x, s.y, p.xDomain[0], p.xDomain[1], plotW);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      const path = () => {
        ctx.beginPath();
        idx.forEach((i, k) => {
          const x = xs(s.x(i));
          const y = ys(s.y(i));
          if (k === 0) ctx.moveTo(x, y);
          else if (s.step) {
            ctx.lineTo(x, ys(s.y(idx[k - 1])));
            ctx.lineTo(x, y);
          } else ctx.lineTo(x, y);
        });
      };
      if (s.faint) {
        path();
        ctx.globalAlpha = 0.28;
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.stroke();
        ctx.globalAlpha = 1;
        continue;
      }
      path();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width ?? 2;
      ctx.setLineDash(s.dash ?? []);
      ctx.stroke();
      ctx.setLineDash([]);
      // Dots for sparse series, or when there are only a few points.
      if (s.markers || idx.length <= 24) {
        const r = idx.length <= 24 ? 3.5 : 2.5;
        for (const i of idx) {
          ctx.beginPath();
          ctx.arc(xs(s.x(i)), ys(s.y(i)), r, 0, Math.PI * 2);
          ctx.fillStyle = s.color;
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = "#11161a";
          ctx.stroke();
        }
      }
    }
    // Settings changes: thin dashed lines, quiet.
    if (p.marks?.length) {
      ctx.strokeStyle = "rgba(160,200,225,0.32)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      for (const m of p.marks) {
        const x = Math.round(xs(m)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, PAD.t);
        ctx.lineTo(x, size.h - PAD.b);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    // Crosshair.
    if (hoverGen !== null) {
      const x = Math.round(xs(hoverGen)) + 0.5;
      ctx.strokeStyle = "rgba(223,231,236,0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, PAD.t);
      ctx.lineTo(x, size.h - PAD.b);
      ctx.stroke();
      for (const s of p.series) {
        if (s.hidden || s.faint || s.n === 0) continue;
        const i = nearestIndex(s.n, s.x, hoverGen);
        const sx = xs(s.x(i));
        if (Math.abs(s.x(i) - hoverGen) > Math.max(2, (p.xDomain[1] - p.xDomain[0]) * 0.03) && !s.markers) continue;
        ctx.beginPath();
        ctx.arc(sx, ys(s.y(i)), 4, 0, Math.PI * 2);
        ctx.fillStyle = s.color;
        ctx.fill();
        ctx.strokeStyle = "#11161a";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    ctx.restore();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size, xs, ys, p.series, p.version, p.yTicks, p.xDomain, hoverGen, p.marks]);

  const tooltip = useMemo(() => {
    if (hoverGen === null || !mine) return null;
    const rows = p.series
      .filter((s) => !s.hidden && !s.faint && s.n > 0)
      .map((s) => {
        const i = nearestIndex(s.n, s.x, hoverGen);
        return { s, i, gx: s.x(i) };
      });
    if (!rows.length) return null;
    return rows;
  }, [hoverGen, p.series, mine]);

  const hx = hoverGen === null ? 0 : xs(hoverGen);
  // A settings change within a few pixels of the pointer.
  const mark = hoverGen !== null && mine && p.marks?.length ? markNear(p.marks, hoverGen, (4 * (p.xDomain[1] - p.xDomain[0])) / Math.max(1, size.w - PAD.l - PAD.r)) : null;

  return (
    <div className={`chart${p.bare ? " bare" : ""}`}>
      {!p.bare && (
        <div className="chart-head">
          <div>
            <div className="chart-title">
              {p.title}
              {p.subtitle && <InfoTip text={p.subtitle} />}
            </div>
          </div>
          {p.right}
        </div>
      )}
      <div className="chart-legend" style={p.bare ? { display: "none" } : undefined}>
        {p.series
          .filter((s) => !s.hidden && !s.faint)
          .map((s) => (
            <span key={s.key} className="leg">
              <svg width="18" height="8">
                <line x1="1" y1="4" x2="17" y2="4" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash?.join(" ")} strokeLinecap="round" />
                {s.markers && <circle cx="9" cy="4" r="2.6" fill={s.color} />}
              </svg>
              {s.label}
              <b>{s.n ? s.format(s.y(s.n - 1)) : "—"}</b>
            </span>
          ))}
      </div>
      <div
        className="chart-plot"
        ref={wrap}
        onPointerEnter={() => setMine(true)}
        onPointerMove={(e) => {
          if (!mine) setMine(true);
          const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
          const px = e.clientX - r.left;
          if (px < PAD.l || px > size.w - PAD.r) {
            trainStore.getState().set({ hoverGen: null });
            return;
          }
          const g = Math.round(xs.invert(px));
          if (g !== trainStore.getState().hoverGen) trainStore.getState().set({ hoverGen: Math.max(p.xDomain[0], Math.min(p.xDomain[1], g)) });
        }}
        onPointerLeave={() => {
          setMine(false);
          trainStore.getState().set({ hoverGen: null });
        }}
        onClick={() => {
          const g = trainStore.getState().hoverGen;
          if (g !== null) p.onPick?.(g);
        }}
        style={{ cursor: p.onPick ? "pointer" : "crosshair" }}
      >
        <canvas ref={canvas} style={{ width: "100%", height: "100%", display: "block" }} />
        {p.series.every((s) => s.n === 0) && p.empty && <div className="chart-empty">{p.empty}</div>}
        {(tooltip || mark !== null) && (
          <div className="chart-tip" style={{ left: hx > size.w * 0.6 ? undefined : hx + 12, right: hx > size.w * 0.6 ? size.w - hx + 12 : undefined }}>
            <div className="tip-gen">brain {hoverGen}</div>
            {mark !== null && <div className="tip-note">{settingsChangedText(mark)}</div>}
            {tooltip?.map(({ s, i, gx }) => {
              const b = bandAt(s.band, i);
              return (
                <div key={s.key}>
                  <div className="tip-row">
                    <i style={{ background: s.color }} />
                    <span>{b ? `${s.label} · share of tries` : s.label}</span>
                    <b>
                      {s.format(s.y(i))}
                      {gx !== hoverGen && <small> @{gx}</small>}
                    </b>
                  </div>
                  {b && (
                    <>
                      <div className="tip-row">
                        <i style={{ background: s.color, opacity: 0.35 }} />
                        <span>courses finished every time</span>
                        <b>{s.format(b.lo)}</b>
                      </div>
                      <div className="tip-row">
                        <i style={{ background: s.color, opacity: 0.35 }} />
                        <span>courses finished at least once</span>
                        <b>{s.format(b.hi)}</b>
                      </div>
                    </>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

/**
 * Trailing moving average whose window grows with the run (1 = raw for short
 * runs, at most 10). Real runs can go from 0 to 100 % in a handful of
 * generations, so a fixed slow average would lag far behind the truth.
 */
export function trailingMean(values: number[]): number[] {
  const w = Math.max(1, Math.min(10, Math.round(values.length / 25)));
  const out = new Array<number>(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= w) sum -= values[i - w];
    out[i] = sum / Math.min(i + 1, w);
  }
  return out;
}

const fmtPct = (v: number) => pct(v);

/** The band behind the new-terrain line: only evaluations made with several tries. */
export function headlineBand(evals: EvalStats[]): BandPoint[][] {
  return bandRuns(evals, (e) => e.generation, (e) => headlineValidation(e).score);
}
const pctTicks = [0, 0.25, 0.5, 0.75, 1];
const unitTicks = [0, 0.5, 1];
const UNIT: [number, number] = [0, 1];
const fmtNum = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

export function TrainCharts({ run, version, onPick }: { run: RunDetail; version: number; onPick?(g: number): void }) {
  const gens = run.gens;
  const evals = run.evals;
  const last = latestGen(run);
  const maxGen = Math.max(last?.generation ?? 0, evals.length ? evals[evals.length - 1].generation : 0);
  // Round the axis up a little so the line does not hug the right edge.
  const xDomain = useMemo<[number, number]>(() => {
    const [lo, hi] = generationDomain(maxGen);
    const step = hi < 50 ? 5 : hi < 200 ? 10 : hi < 1000 ? 50 : 100;
    return [lo, Math.ceil((hi + 1) / step) * step];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [Math.ceil(maxGen / 5)]);

  const smoothSeen = useMemo(() => trailingMean(gens.map((g) => g.champion_completion)), [gens]);
  const testEvals = useMemo(() => evals.filter((e) => e.test !== null), [evals]);

  const gx = (i: number) => gens[i].generation;
  // Without generated terrain there is no difficulty level: the server reports the
  // whole validation set as the trained range, so a second line would repeat it.
  const anyTrained = run.config.courses_per_gen > 0 && evals.some((e) => headlineValidation(e).trainedRange);
  const genSeries = useMemo<Series[]>(
    () => [
      { key: "seen-raw", label: "seen (raw)", color: SERIES.seen, faint: true, hidden: true, n: gens.length, x: gx, y: (i) => gens[i].champion_completion, format: fmtPct },
      { key: "seen", label: "Practice", color: SERIES.seen, n: gens.length, x: gx, y: (i) => smoothSeen[i], format: fmtPct },
      {
        key: "val",
        label: anyTrained ? "New terrain · up to practised difficulty" : "New terrain",
        color: SERIES.validation,
        markers: true,
        n: evals.length,
        x: (i) => evals[i].generation,
        y: (i) => headlineValidation(evals[i]).score.completion,
        format: fmtPct,
        band: headlineBand(evals),
      },
      ...(anyTrained
        ? [{ key: "valall", label: "New terrain · every difficulty", color: SERIES.validation, dash: [2, 3], width: 1.25, n: evals.length, x: (i: number) => evals[i].generation, y: (i: number) => evals[i].validation.completion, format: fmtPct }]
        : []),
      { key: "test", label: "Saved courses not practised on", color: SERIES.test, dash: [5, 4], markers: true, n: testEvals.length, x: (i) => testEvals[i].generation, y: (i) => testEvals[i].test!.completion, format: fmtPct },
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version],
  );

  const words = learnerWords(run.summary.learner);
  const fitSeries = useMemo<Series[]>(
    () => [
      { key: "best", label: words.scoreBest, color: SERIES.test, width: 1.5, n: gens.length, x: gx, y: (i) => gens[i].fitness_best, format: fmtNum },
      { key: "mean", label: words.scoreMean, color: SERIES.context, width: 1.5, n: gens.length, x: gx, y: (i) => gens[i].fitness_mean, format: fmtNum },
      { key: "champ", label: "Best brain", color: SERIES.seen, n: gens.length, x: gx, y: (i) => gens[i].champion_fitness, format: fmtNum },
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version, words],
  );
  const fitDomain = useMemo(() => {
    const vals: number[] = [];
    for (const g of gens) vals.push(g.fitness_best, g.fitness_mean, g.champion_fitness);
    return paddedExtent(vals);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);
  const fitTicks = useMemo(() => niceTicks(fitDomain[0], fitDomain[1], 3), [fitDomain]);

  const diffSeries = useMemo<Series[]>(
    () => [{ key: "diff", label: "Difficulty", color: "#9fb0bb", step: true, width: 1.5, n: gens.length, x: gx, y: (i) => gens[i].difficulty, format: (v) => v.toFixed(2) }],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version],
  );

  const waiting = <>Waiting for the first generation…</>;

  return (
    <div className="charts">
      <LineChart
        title="How often it reaches the goal"
        subtitle="How often the best brain reaches the goal: on what it practises, and on new terrain it has never practised on. When each new course is tried several times, the line is the share of tries that reached the goal, and the shaded band runs from the courses finished every time to those finished at least once. Click the chart to watch the best brain from that point of training."
        series={genSeries}
        xDomain={xDomain}
        yDomain={UNIT}
        yTicks={pctTicks}
        yFormat={(v) => `${Math.round(v * 100)}%`}
        version={version}
        onPick={onPick}
        empty={waiting}
        marks={run.config_changes}
      />
      <LineChart title="Score" subtitle={`Advanced. Score per attempt: (progress + finish bonus) ÷ gait penalties − effort and falls. ${words.scoreTip}`} series={fitSeries} xDomain={xDomain} yDomain={fitDomain} yTicks={fitTicks} yFormat={fmtNum} version={version} onPick={onPick} empty={waiting} marks={run.config_changes} />
      <LineChart
        title="Difficulty"
        subtitle={run.config.courses_per_gen > 0 ? "How hard its generated practice terrain is, 0–1" : "No generated terrain in this session, so this stays put"}
        series={diffSeries}
        xDomain={xDomain}
        yDomain={UNIT}
        yTicks={unitTicks}
        yFormat={(v) => v.toFixed(1)}
        version={version}
        onPick={onPick}
        empty={waiting}
        marks={run.config_changes}
      />
    </div>
  );
}
