// The body search's own panels: one "Body search" panel (its state, its
// controls and the living bodies as cards in one row: which one is training,
// which one is on screen, the scores), the chosen body's attempts in the
// usual arena, the family tree (who came from whom, the starting design on
// the left), "best body against the starting design" round by round, and the
// chosen body's details with "Save as" for a changed body. The starting
// design is the robot itself and its brain the robot's brain. A body is an
// ordinary run, so the panels of any brain show it too (TrainViews.tsx).
// "Discard" ends a stopped search: the changed bodies go, the robot keeps its
// brain.
import { useEffect, useMemo, useRef, useState } from "react";
import type { BodyVariant, SearchDetail, SearchInfo } from "../../api/types";
import { Panel } from "../../components/Panel";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { panelOpen, usePanels } from "../../state/view";
import { setRobot } from "../../state/selections";
import { ask } from "../../state/ask";
import { bodyStats } from "../../model/body";
import { formatAmount, statLines } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { BudgetMeter, limitText } from "./BodySummary";
import { LearnerTag, PauseGlyph, useTrainingControls, type TrainingControls } from "./TrainPanels";
import { trainStore, useTrain } from "./trainStore";
import { upsertSummary } from "./runModel";
import { useSearch } from "./searchStore";
import { getSearchSync, getTrainSync, refreshTraining } from "./sync";
import { ArenaCanvas, PlaybackBar, type LiveControl } from "./Arena";
import { CoursePicker } from "../pickers/CoursePicker";
import { brainOf, discardQuestion } from "./oneBrain";
import {
  bodyName,
  bodyNameLower,
  changesSentence,
  changesShort,
  coursesText,
  familyTree,
  firstReplacementRound,
  inCourses,
  latestScore,
  lifeText,
  lineage,
  protectedFor,
  roundProgress,
  roundSeries,
  roundText,
  stopAtText,
  searchSetSize,
} from "./searchModel";


/**
 * The body in training, held steady across the moment between two bodies:
 * the server says `training: null` when it leaves a body and the next id when
 * it enters the next, so a null is shown only once it lasts (a comparison).
 */
export function useSteadyTraining(s: Pick<SearchInfo, "id" | "status" | "training"> | null | undefined): number | null {
  const now = s?.training ?? null;
  const [shown, setShown] = useState<number | null>(now);
  useEffect(() => {
    if (now !== null || !s || s.status === "stopped") {
      setShown(now);
      return;
    }
    const t = setTimeout(() => setShown(null), 1500);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [now, s?.status, s?.id]);
  return !s || s.status === "stopped" ? null : (now ?? shown);
}

/** Rounds listed under a body; older ones are in the chart. */
const MAX_SCORE_ROWS = 8;


/** "1st", "2nd", "3rd", "4th" … */
export function ordinal(n: number): string {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${s}`;
}

// ---------------------------------------------------------------- status and controls

const SEARCH_STATUS: Record<SearchInfo["status"], string> = { running: "Searching", paused: "Paused", stopped: "Not searching" };

/** A search's live entry in the list (the detail's own copy is as old as its last fetch). */
function useLiveInfo(detail: SearchDetail): SearchInfo {
  return useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
}

/** The one status of a search: a chip, then the round. */
function SearchStatus({ detail, s }: { detail: SearchDetail; s: SearchInfo }) {
  const training = useSteadyTraining(s);
  const stopAt = stopAtText(s);
  const comparing = s.status === "running" && training === null;
  return (
    <span className="search-status">
      <span className={`status-chip ${s.status}`}>
        <i />
        {comparing ? "Comparing" : SEARCH_STATUS[s.status]}
      </span>
      <Tip text={`Rounds done: ${s.round}${stopAt ? `; it ${stopAt}` : "; it runs until you stop it"}. In a round every living body trains ${detail.summary.config.stage_generations} generations, one body at a time, then all are compared on the same test.`}>
        <span tabIndex={0}>
          {roundText(s)}
          {s.stop_at_round !== null && s.status !== "stopped" ? ` of ${s.stop_at_round}` : ""}
        </span>
      </Tip>
      <LearnerTag kind={s.learner} />
    </span>
  );
}

/** The search's controls (the robot's training controls): pause, stop and train more; and Discard when it is stopped. */
function SearchControls({ s, c, onError }: { s: SearchInfo; c: TrainingControls; onError(e: string | null): void }) {
  const ready = useApp(selectServerReady);
  const runs = useTrain((x) => x.runs);
  const [discarding, setDiscarding] = useState(false);
  const [rounds, setRounds] = useState("");
  const roundsValue = rounds.trim() === "" ? null : Number(rounds);
  const roundsBad = roundsValue !== null && !(Number.isInteger(roundsValue) && roundsValue >= 1);

  const discard = async (d: SearchDetail) => {
    const brainGens = brainOf(s.robot_id, runs)?.generation ?? d.summary.variants.find((v) => v.id === 0)?.generations ?? 0;
    if ((await ask(discardQuestion(s.robot_name, Math.max(0, s.bodies - 1), brainGens))) !== "discard") return;
    setDiscarding(true);
    onError(null);
    const e = await getSearchSync().deleteSearch(s.id);
    setDiscarding(false);
    if (e) return onError(e);
    // The robot's brain is shown next, an ordinary brain again.
    void refreshTraining();
  };
  const detail = useSearch((x) => (x.detail?.info.id === s.id ? x.detail : null));

  if (c.status !== "stopped") {
    return (
      <>
        {c.status === "running" ? (
          <Tip text={c.pauseTip}>
            <button className="btn small" disabled={!ready} onClick={c.pause}>
              <PauseGlyph /> Pause
            </button>
          </Tip>
        ) : (
          <button className="btn small primary" disabled={!ready} onClick={c.unpause}>
            {Icon.play} Resume
          </button>
        )}
        <Tip text={c.stopTip}>
          <button className="btn small ghost" disabled={!ready} onClick={c.stop}>
            {Icon.stop} Stop
          </button>
        </Tip>
      </>
    );
  }
  return (
    <>
      <Tip text={c.trainMoreTip}>
        <button className="btn small primary" disabled={!c.canTrainMore || discarding || roundsBad} onClick={() => void c.trainMore(roundsValue)}>
          {Icon.play} {c.trainMoreLabel}
        </button>
      </Tip>
      <Tip text="Stop by itself after this many more rounds. Leave it empty to keep going until you stop it.">
        <label className="rh-rounds">
          for
          <input className={`text-input mono${roundsBad ? " invalid" : ""}`} value={rounds} onChange={(e) => setRounds(e.target.value)} placeholder="any" inputMode="numeric" aria-label="Rounds before it stops" />
          more rounds
        </label>
      </Tip>
      <Tip text="End the body search: the changed bodies go with their brains, and the robot keeps its brain as the search trained it. Robots saved from it stay.">
        <button className="btn small danger-btn" disabled={!ready || c.busy || discarding || !detail} onClick={() => detail && void discard(detail)}>
          {Icon.trash} Discard
        </button>
      </Tip>
    </>
  );
}

/** The search in one panel: its state, its controls, and every body in a row. */
export function SearchPanel({ detail }: { detail: SearchDetail }) {
  const s = useLiveInfo(detail);
  const c = useTrainingControls(s.robot_id);
  const [err, setErr] = useState<string | null>(null);
  const shownErr = err ?? c.err;
  return (
    <Panel
      id="search.view"
      title="Body search"
      tip="Several bodies, each with its own brain. Every round each living body trains in turn, then all are compared on the same test; weaker bodies are retired and changed copies of better ones take their places, starting with the parent's brain. The starting design is the robot itself, its brain the robot's brain, and it is never retired. Click a body to watch it: every panel shows that body."
      meta={<SearchStatus detail={detail} s={s} />}
      right={<SearchControls s={s} c={c} onError={setErr} />}
      className="search-panel"
    >
      {shownErr && <p className="note search-err">{shownErr}</p>}
      <BodiesStrip detail={detail} s={s} />
    </Panel>
  );
}

// ---------------------------------------------------------------- the bodies

/** What a body is, for its tooltip: its change, where it came from, its latest score, its life. */
function bodyTip(v: BodyVariant, n: number | null): string {
  const made = v.parent === null ? "" : ` Made from ${bodyNameLower(v.parent)} ${v.born === 0 ? "at the start" : `after round ${v.born}`}.`;
  const score = latestScore(v);
  return `${bodyName(v.id)}: ${changesSentence(v.changes)}${made} ${score && n !== null ? `Latest score ${coursesText(inCourses(score.score.completion, n))} of ${n}, ${ordinal(score.rank)} in round ${score.round}.` : "Not compared yet."} ${lifeText(v)}.`;
}

/**
 * The bodies being tested now as cards in one row: the starting design, then
 * the other living bodies (a retired body on screen is added at the end). The
 * card outlined is the body on screen; the one with the green line is the
 * body in training, with its generation. The line along the bottom of a card
 * is how far that body is through the round.
 */
export function BodiesStrip({ detail, s }: { detail: SearchDetail; s: SearchInfo }) {
  const chosen = useSearch((x) => x.body);
  const training = useSteadyTraining(s);
  const runs = useTrain((x) => x.runs);
  const variants = detail.summary.variants;
  const bodies = useMemo(() => new Map(detail.bodies.map((b) => [b.variant, b])), [detail.bodies]);
  const n = searchSetSize(detail.summary);
  const best = detail.summary.round > 0 ? detail.summary.best : null;
  const stage = detail.summary.config.stage_generations;
  const start = detail.summary.start_generation ?? 0;
  // The retired bodies are in the family tree; one that is on screen is shown here too, after the living.
  const shown = [...variants.filter((v) => v.retired === null), ...variants.filter((v) => v.retired !== null && v.id === chosen)];
  const generation = (id: number): number | null => {
    const runId = bodies.get(id)?.run_id;
    return runId ? (runs.find((r) => r.id === runId)?.generation ?? null) : null;
  };

  // The body on screen stays in view: Live moves it from card to card.
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scroller.current;
    const card = el?.querySelector<HTMLElement>(".body-card.on");
    if (!el || !card) return;
    const left = card.offsetLeft;
    const right = left + card.offsetWidth;
    if (left < el.scrollLeft) el.scrollLeft = Math.max(0, left - 14);
    else if (right > el.scrollLeft + el.clientWidth) el.scrollLeft = right - el.clientWidth + 14;
  }, [chosen, shown.length]);

  return (
    <div className="bodies-strip" ref={scroller}>
      {shown.map((v) => {
        const robot = bodies.get(v.id)?.robot;
        const score = latestScore(v);
        const on = chosen === v.id;
        const now = training === v.id && s.status !== "stopped";
        const gen = generation(v.id);
        const progress = v.retired === null ? roundProgress(gen, s.round, stage, start) : null;
        return (
          <Tip key={v.id} text={bodyTip(v, n)}>
            <button className={`body-card${on ? " on" : ""}${now ? " training" : ""}${v.retired !== null ? " retired" : ""}`} aria-current={on} onClick={() => getSearchSync().showBody(v.id)}>
              {robot ? <BodyPicture robot={robot} height={44} look="friendly" /> : <span className="body-pic" style={{ height: 44 }} />}
              <span className="bc-name">
                {bodyName(v.id)}
                {best === v.id && <span className="bc-badge">best</span>}
              </span>
              {now ? (
                <span className={`bc-line now${s.status === "paused" ? " paused" : ""}`}>
                  <i className={`run-led ${s.status}`} />
                  {s.status === "paused" ? "paused" : "training"}
                  {gen !== null ? ` · gen ${gen}` : ""}
                </span>
              ) : (
                <span className="bc-line">{v.retired !== null ? `retired, round ${v.retired}` : changesShort(v.changes)}</span>
              )}
              <span className="bc-score mono">{score && n !== null ? `${coursesText(inCourses(score.score.completion, n))} of ${n}` : "not compared yet"}</span>
              {progress !== null && (
                <span className="bc-progress">
                  <i style={{ width: `${Math.round(progress * 100)}%` }} />
                </span>
              )}
            </button>
          </Tip>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------- family tree

/** Remembered with the panels' open states: draw the retired lines too. */
const TREE_ALL = "search.tree.retired";
const TREE_ROW = 30;
const NODE_H = 24;
const NODE_W = 228;
const ROOT_W = 176;
const TREE_GAP = 30;

/**
 * Who came from whom: the starting design on the left, every body beside
 * the one it was made from. Only the lines that still live are drawn (a
 * body counts the retired ones made from it, "+3"); "retired" draws them
 * all. The body on screen is outlined, with its line of parents.
 */
export function FamilyTreePanel({ detail }: { detail: SearchDetail }) {
  const all = usePanels((p) => panelOpen(p.open, TREE_ALL, false));
  const summary = detail.summary;
  const grace = summary.config.grace;
  const first = firstReplacementRound(summary);
  const retired = summary.variants.some((v) => v.retired !== null);
  return (
    <Panel
      id="search.tree"
      title="Family tree"
      tip={`Who came from whom: the starting design on the left, every body beside the one it was made from. After each round the bodies are compared; the weaker half is retired and changed copies of the better ones take their places. A new body is a copy of its parent with one change (two when a mirror pair changes together) and starts with its parent's brain. It cannot be retired in its first ${grace === 1 ? "comparison" : `${grace} comparisons`}, and the starting design never is. "+3" on a body counts retired bodies made from it that are not drawn. Click a body to see it and watch it.`}
      meta={`${detail.info.living} living · ${summary.variants.length} made${first !== null ? ` · new bodies after round ${first}` : ""}`}
      right={
        retired ? (
          <Tip text="Draw every body the search has made, the retired ones too. Off: only the lines that still live.">
            <button className={`chip-toggle${all ? " on" : ""}`} aria-pressed={all} onClick={() => usePanels.getState().setOpen(TREE_ALL, !all)}>
              retired
            </button>
          </Tip>
        ) : undefined
      }
      className="tree-panel"
    >
      <FamilyTree detail={detail} all={all} />
    </Panel>
  );
}

function FamilyTree({ detail, all }: { detail: SearchDetail; all: boolean }) {
  const s = useLiveInfo(detail);
  const chosen = useSearch((x) => x.body);
  const training = useSteadyTraining(s);
  const variants = detail.summary.variants;
  const layout = useMemo(() => familyTree(variants, { all, keep: chosen }), [variants, all, chosen]);
  const byId = useMemo(() => new Map(variants.map((v) => [v.id, v])), [variants]);
  const ancestors = useMemo(() => new Set(chosen !== null ? lineage(variants, chosen) : []), [variants, chosen]);
  const n = searchSetSize(detail.summary);
  const best = detail.summary.round > 0 ? detail.summary.best : null;

  const rootW = layout.nodes.every((t) => t.depth > 0 || t.id === 0) ? ROOT_W : NODE_W;
  const left = (depth: number) => (depth === 0 ? 0 : rootW + TREE_GAP + (depth - 1) * (NODE_W + TREE_GAP));
  const width = (t: { id: number; depth: number }) => (t.depth === 0 && t.id === 0 ? ROOT_W : NODE_W);
  const top = (row: number) => row * TREE_ROW + (TREE_ROW - NODE_H) / 2;
  const at = useMemo(() => new Map(layout.nodes.map((t) => [t.id, t])), [layout]);
  const w = left(layout.columns - 1) + (layout.columns > 1 ? NODE_W : rootW);
  const h = layout.rows * TREE_ROW;

  // The body on screen stays in view: Live moves it from body to body, and the tree grows.
  const scroller = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scroller.current;
    const node = el?.querySelector<HTMLElement>(".tnode.on");
    if (!el || !node) return;
    const pad = 14;
    const x1 = node.offsetLeft;
    const x2 = x1 + node.offsetWidth;
    if (x1 < el.scrollLeft + pad) el.scrollLeft = Math.max(0, x1 - pad);
    else if (x2 > el.scrollLeft + el.clientWidth - pad) el.scrollLeft = x2 - el.clientWidth + pad;
    const y1 = node.offsetTop;
    const y2 = y1 + node.offsetHeight;
    if (y1 < el.scrollTop + pad) el.scrollTop = Math.max(0, y1 - pad);
    else if (y2 > el.scrollTop + el.clientHeight - pad) el.scrollTop = y2 - el.clientHeight + pad;
  }, [chosen, layout]);

  return (
    <div className="tree-scroll" ref={scroller}>
      <div className="tree" style={{ width: w, height: h }}>
        <svg width={w} height={h} className="tree-lines">
          {layout.nodes.map((t) => {
            const p = t.parent !== null ? at.get(t.parent) : undefined;
            if (!p) return null;
            // From the right of the parent to the left of the child, bending midway.
            const x1 = left(p.depth) + width(p);
            const y1 = top(p.row) + NODE_H / 2;
            const x2 = left(t.depth);
            const y2 = top(t.row) + NODE_H / 2;
            const mid = (x1 + x2) / 2;
            const cls = ancestors.has(t.id) ? " on" : byId.get(t.id)?.retired !== null ? " retired" : "";
            return <path key={t.id} d={`M${x1} ${y1} C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`} className={`tree-edge${cls}`} />;
          })}
        </svg>
        {layout.nodes.map((t) => {
          const v = byId.get(t.id)!;
          const score = latestScore(v);
          const now = training === t.id && s.status !== "stopped";
          const on = chosen === t.id;
          const more = t.hidden > 0 ? ` ${t.hidden === 1 ? "1 retired body" : `${t.hidden} retired bodies`} made from it ${t.hidden === 1 ? "is" : "are"} not drawn.` : "";
          return (
            <Tip key={t.id} text={bodyTip(v, n) + more}>
              <button
                className={`tnode${on ? " on" : ""}${v.retired !== null ? " retired" : ""}${now ? " training" : ""}`}
                style={{ left: left(t.depth), top: top(t.row), width: width(t), height: NODE_H }}
                aria-current={on}
                onClick={() => getSearchSync().showBody(t.id)}
              >
                {now && <i className={`run-led ${s.status}`} />}
                <span className="tn-name">{bodyName(t.id)}</span>
                {best === t.id && <span className="bc-badge">best</span>}
                {v.parent !== null && <span className="tn-change">{changesShort(v.changes)}</span>}
                <span className="tn-score mono">{score && n !== null ? coursesText(inCourses(score.score.completion, n)) : v.retired === null && v.parent !== null ? "new" : ""}</span>
                {t.hidden > 0 && <span className="tn-more mono">+{t.hidden}</span>}
              </button>
            </Tip>
          );
        })}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- best against design

const PADC = { l: 30, r: 10, t: 8, b: 18 };
const BEST_COLOR = "#62c6e3";
const DESIGN_COLOR = "#f2c14e";

/** The best body against the starting design, round by round, in courses out of the set's size. */
function SearchChart({ detail }: { detail: SearchDetail }) {
  const pts = useMemo(() => roundSeries(detail.summary), [detail.summary]);
  const wrap = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 300, h: 160 });
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    const el = wrap.current!;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      setSize({ w: Math.max(80, Math.round(r.width)), h: Math.max(60, Math.round(r.height)) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const n = pts[0]?.n ?? searchSetSize(detail.summary) ?? 32;
  const r1 = Math.max(2, pts.length ? pts[pts.length - 1].round : 2);
  const x = (r: number) => PADC.l + ((r - 1) / Math.max(1, r1 - 1)) * (size.w - PADC.l - PADC.r);
  // Zoomed to the scores (whole courses, at least 4 apart), so a lead of a course or two shows.
  const vals = pts.flatMap((p) => [p.bestCourses, p.designCourses]);
  const lo = vals.length ? Math.max(0, Math.floor(Math.min(...vals)) - 1) : 0;
  const hi = vals.length ? Math.min(n, Math.max(lo + 4, Math.ceil(Math.max(...vals)) + 1)) : n;
  const y = (c: number) => size.h - PADC.b - ((c - lo) / Math.max(1e-9, hi - lo)) * (size.h - PADC.t - PADC.b);
  const line = (k: "bestCourses" | "designCourses") => pts.map((p, i) => `${i ? "L" : "M"}${x(p.round).toFixed(1)},${y(p[k]).toFixed(1)}`).join(" ");
  const ticks = [...new Set([lo, Math.round((lo + hi) / 2), hi])];
  const hp = hover !== null ? pts.find((p) => p.round === hover) : undefined;
  const last = pts[pts.length - 1];
  return (
    <div className="chart search-chart">
      <div className="chart-legend">
        <span className="leg">
          <svg width="18" height="8">
            <line x1="1" y1="4" x2="17" y2="4" stroke={BEST_COLOR} strokeWidth="2" />
          </svg>
          best body
          <b>{last ? `${coursesText(last.bestCourses)} of ${n}` : "—"}</b>
        </span>
        <span className="leg">
          <svg width="18" height="8">
            <line x1="1" y1="4" x2="17" y2="4" stroke={DESIGN_COLOR} strokeWidth="2" strokeDasharray="4 3" />
          </svg>
          starting design
          <b>{last ? `${coursesText(last.designCourses)} of ${n}` : "—"}</b>
        </span>
      </div>
      <div
        className="chart-plot"
        ref={wrap}
        onPointerMove={(e) => {
          if (!pts.length) return;
          const r = e.currentTarget.getBoundingClientRect();
          const px = e.clientX - r.left;
          let best = pts[0].round;
          for (const p of pts) if (Math.abs(x(p.round) - px) < Math.abs(x(best) - px)) best = p.round;
          setHover(best);
        }}
        onPointerLeave={() => setHover(null)}
      >
        <svg width={size.w} height={size.h} style={{ position: "absolute", inset: 0 }}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={PADC.l} x2={size.w - PADC.r} y1={y(t)} y2={y(t)} stroke="rgba(140,180,205,0.08)" />
              <text x={PADC.l - 5} y={y(t)} fill="var(--muted)" fontSize="10" textAnchor="end" dominantBaseline="middle">
                {t}
              </text>
            </g>
          ))}
          {pts
            .filter((_, i) => i % Math.max(1, Math.ceil(pts.length / Math.max(2, Math.floor(size.w / 40)))) === 0 || i === pts.length - 1)
            .map((p) => (
              <text key={p.round} x={x(p.round)} y={size.h - 4} fill="var(--muted)" fontSize="10" textAnchor="middle">
                {p.round}
              </text>
            ))}
          {hp && <line x1={x(hp.round)} x2={x(hp.round)} y1={PADC.t} y2={size.h - PADC.b} stroke="rgba(223,231,236,0.35)" />}
          <path d={line("designCourses")} fill="none" stroke={DESIGN_COLOR} strokeWidth="2" strokeDasharray="4 3" />
          <path d={line("bestCourses")} fill="none" stroke={BEST_COLOR} strokeWidth="2" />
          {pts.map((p) => (
            <g key={p.round}>
              <circle cx={x(p.round)} cy={y(p.designCourses)} r={p.round === hover ? 4 : 2.5} fill={DESIGN_COLOR} />
              <circle cx={x(p.round)} cy={y(p.bestCourses)} r={p.round === hover ? 4 : 2.5} fill={BEST_COLOR} />
            </g>
          ))}
        </svg>
        {!pts.length && <div className="chart-empty">The first comparison comes at the end of round 1.</div>}
        {hp && (
          <div className="chart-tip" style={{ left: x(hp.round) > size.w * 0.6 ? undefined : x(hp.round) + 12, right: x(hp.round) > size.w * 0.6 ? size.w - x(hp.round) + 12 : undefined }}>
            <div className="tip-gen">
              round {hp.round} · {hp.generations} generations
            </div>
            <div className="tip-row">
              <i style={{ background: BEST_COLOR }} />
              <span>best: {bodyNameLower(hp.best)}</span>
              <b>
                {coursesText(hp.bestCourses)} of {hp.n}
              </b>
            </div>
            <div className="tip-row">
              <i style={{ background: DESIGN_COLOR }} />
              <span>starting design</span>
              <b>
                {coursesText(hp.designCourses)} of {hp.n}
              </b>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function SearchChartPanel({ detail }: { detail: SearchDetail }) {
  const n = searchSetSize(detail.summary) ?? 32;
  return (
    <Panel
      id="search.chart"
      title="Best body vs start"
      tip={`After every round all living bodies are compared on the same new courses, each tried ${detail.summary.config.tries} times. Scores are in courses out of ${n}: the share of tries that reached the goal, times the number of courses. The starting design trains like every other body, so the gap is what a different body is worth at the same training.`}
    >
      <SearchChart detail={detail} />
    </Panel>
  );
}

// ---------------------------------------------------------------- chosen body

/** Mass, size and motor power of a body against the design's and the budgets. */
function BodyStatsBlock({ v, design, detail }: { v: BodyVariant; design: BodyVariant | undefined; detail: SearchDetail }) {
  const d = design?.stats ?? bodyStats(detail.design);
  const lines = statLines(d, v.stats, detail.summary.config.budget);
  return (
    <div className="body-stats">
      {lines.map((l) => (
        <Tip key={l.key} text={`Starting design ${formatAmount(l.design)} ${l.unit}; the limit is ${limitText(l)}`}>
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
  );
}

export function SearchBodySection({ detail, id }: { detail: SearchDetail; id: number }) {
  const v = detail.summary.variants.find((x) => x.id === id);
  const body = detail.bodies.find((b) => b.variant === id);
  const design = detail.summary.variants.find((x) => x.id === 0);
  const n = searchSetSize(detail.summary);
  if (!v || !body) return null;
  const grace = protectedFor(v, detail.summary.config.grace);
  const line = lineage(detail.summary.variants, id);
  return (
    <Panel
      id="search.body"
      title={bodyName(id)}
      tip={id === 0 ? "The robot itself: its brain is the robot's brain. It trains like every other body and is never retired, so every round shows the best body against it." : "A body the search made: a copy of its parent with one change, trained with its parent's brain as a start."}
      meta={lifeText(v)}
    >
      <BodyPicture robot={body.robot} under={id === 0 ? undefined : detail.design} height={140} rays label={`${bodyName(id)} drawn over the starting design`} />
      {id !== 0 && (
        <div className="body-legend">
          <span>
            <i className="sw design" /> starting design
          </span>
          <span>
            <i className="sw tuned" /> {bodyNameLower(id)}
          </span>
        </div>
      )}
      <p className="note" style={{ margin: "6px 0 0" }}>
        {id === 0 ? "The robot itself." : `Made from ${bodyNameLower(v.parent ?? 0)} ${v.born === 0 ? "at the start" : `after round ${v.born}`}. ${changesSentence(v.changes)}`}
      </p>
      {line.length > 2 && (
        <p className="note" style={{ margin: "2px 0 0" }}>
          Line: {line.map(bodyNameLower).join(" › ")}
        </p>
      )}
      {v.parent !== null && (
        <button className="btn ghost small" style={{ marginTop: 4 }} onClick={() => getSearchSync().showBody(v.parent)}>
          Show {bodyNameLower(v.parent)}
        </button>
      )}
      <p className="note mono" style={{ margin: "6px 0 0" }}>
        {v.parts} parts · {v.joints} hinges · {v.sensors} sensors · {v.generations} generations of training
      </p>
      <BodyStatsBlock v={v} design={design} detail={detail} />
      <div className="body-changes">
        <span className="label">
          scores by round
          <InfoTip text={n !== null ? `Courses out of ${n} at each comparison, and its place among the bodies compared.` : "Its comparisons, oldest first."} />
        </span>
        {v.scores.length === 0 ? (
          <p className="note" style={{ margin: "2px 0 0" }}>
            Not compared yet: the first comparison is at the end of the round it trains in.
          </p>
        ) : (
          <ul>
            {v.scores.length > MAX_SCORE_ROWS && (
              <li>
                <span className="note">
                  {v.scores.length - MAX_SCORE_ROWS} earlier round{v.scores.length - MAX_SCORE_ROWS === 1 ? "" : "s"} in the chart
                </span>
              </li>
            )}
            {v.scores.slice(-MAX_SCORE_ROWS).map((s) => (
              <li key={s.round}>
                <span>
                  round {s.round} · {s.generations} generations · {ordinal(s.rank)}
                </span>
                <b className="mono">{n !== null ? `${coursesText(inCourses(s.score.completion, n))} of ${n}` : `${Math.round(s.score.completion * 100)}%`}</b>
              </li>
            ))}
          </ul>
        )}
        {grace > 0 && (
          <p className="note" style={{ margin: "2px 0 0" }}>
            Protected from retirement for {grace} more comparison{grace === 1 ? "" : "s"}, so its brain has time to adapt.
          </p>
        )}
      </div>
      <SaveBody detail={detail} id={id} />
    </Panel>
  );
}

/**
 * "Save as" on a changed body: a new library robot with this body and its
 * brain. The starting design has none: it is the robot, and its brain is the
 * robot's brain already.
 */
function SaveBody({ detail, id }: { detail: SearchDetail; id: number }) {
  const ready = useApp(selectServerReady);
  const toast = useApp((x) => x.toast);
  const [asking, setAsking] = useState(false);
  const [name, setName] = useState(`${detail.design.name} body ${id}`);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const live = useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
  // Saving a body in training takes its newest saved brain.
  const behind = live.status !== "stopped" && live.training === id ? " It is training right now, so you get its newest saved brain, which can be a few generations behind the one training." : "";
  useEffect(() => {
    setAsking(false);
    setErr(null);
    setName(`${detail.design.name} body ${id}`);
  }, [id, detail.design.name]);
  if (id === 0) return null;
  const save = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await getSearchSync().adopt(detail.info.id, id, name.trim());
      // The new robot arrives trained: show it.
      trainStore.getState().set({ runs: upsertSummary(trainStore.getState().runs, res.run) });
      await useApp.getState().refreshLibrary();
      setRobot(res.robot.id);
      getTrainSync().select(res.run.id);
      toast(`Saved “${res.robot.name}” with its brain.`, "ok");
      setAsking(false);
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };
  return (
    <div style={{ marginTop: 10 }}>
      {!asking ? (
        <Tip text={`Saves this body as a new robot in the library, with its brain and all its training so far. The robot it was bred from is not changed.${behind}`}>
          <button className="btn small primary block" disabled={!ready} onClick={() => setAsking(true)}>
            Save as…
          </button>
        </Tip>
      ) : (
        <div className="field">
          <span className="label">name of the new robot</span>
          <input className="text-input" value={name} autoFocus onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && void save()} aria-label="Name of the new robot" />
          <div className="btn-row" style={{ marginTop: 6 }}>
            <button className="btn small primary" disabled={!ready || busy || !name.trim()} onClick={() => void save()}>
              {busy ? "Saving…" : "Save"}
            </button>
            <button className="btn small ghost" disabled={busy} onClick={() => setAsking(false)}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {err && <p className="note" style={{ color: "var(--danger)", margin: "4px 0 0" }}>{err}</p>}
    </div>
  );
}

// ---------------------------------------------------------------- the arena

/** A search's Live: it follows the search from body to body. */
const SEARCH_LIVE: LiveControl = {
  offered: true,
  onSwitch: (on) => getSearchSync().setLive(on),
  tipOn: "Live: shows the body that is training now, with its newest brain. Each attempt plays to its end, then the newest plays next. Click to stay on the body shown.",
  tipOff: "Live: show the body that is training now, with its newest brain. Each attempt plays to its end, then the newest plays next.",
};
const SEARCH_NOT_LIVE: LiveControl = { ...SEARCH_LIVE, offered: false };

/** The chosen body's attempts, by its own brain, as for any brain. */
export function SearchArenaPanel({ detail }: { detail: SearchDetail }) {
  const s = useLiveInfo(detail);
  const chosen = useSearch((x) => x.body);
  const runData = useTrain((x) => x.run);
  const body = chosen !== null ? detail.bodies.find((b) => b.variant === chosen) : undefined;
  const loaded = runData && body && runData.detail.summary.id === body.run_id ? runData.detail : null;
  // While the next body loads, the one before stays on screen.
  const last = useRef(loaded);
  if (loaded) last.current = loaded;
  const run = loaded ?? (chosen !== null && last.current?.summary.search?.search === detail.info.id ? last.current : null);
  return (
    <Panel id="search.arena" title="Arena" right={<CoursePicker tryAll={false} align="right" />} grow className="arena-panel search-arena">
      <div className="arena">
        {run && chosen !== null ? (
          <ArenaCanvas robot={run.robot} runId={run.summary.id} status={run.summary.status} live={s.status === "stopped" ? SEARCH_NOT_LIVE : SEARCH_LIVE} label={bodyName(chosen)} />
        ) : (
          <div className="chart-empty">Loading the body…</div>
        )}
      </div>
      <PlaybackBar />
    </Panel>
  );
}
