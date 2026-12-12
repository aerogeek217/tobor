// The body search screens: one "Body search" panel (its status, its controls
// and the living bodies as cards in one row: which one is training, which one
// is on screen, the scores), the chosen body's attempts in the usual arena,
// the family tree (every body the search has made, along the rounds), "best
// body against the starting design" round by round, and the chosen body's
// details with "Save as" (or, for the starting design, "Save this brain"). A
// body is an ordinary run, so watching it reuses the arena of any brain.
// "Discard" deletes a stopped search with every body not saved.
import { useEffect, useMemo, useRef, useState } from "react";
import type { BodyVariant, SearchDetail, SearchInfo } from "../../api/types";
import { Panel } from "../../components/Panel";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { setRobot, setSide } from "../../state/selections";
import { ask } from "../../state/ask";
import { bodyStats } from "../../model/body";
import { formatAmount, statLines } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { BudgetMeter, limitText } from "./BodySummary";
import { LearnerTag, PauseGlyph } from "./TrainPanels";
import { activeRun, trainStore, useTrain } from "./trainStore";
import { upsertSummary } from "./runModel";
import { useSearch } from "./searchStore";
import { getSearchSync, getTrainSync, refreshTraining } from "./sync";
import { ArenaCanvas, PlaybackBar, type LiveControl } from "./Arena";
import { CoursePicker } from "../pickers/CoursePicker";
import { brainOf, discardQuestion, replaceQuestion } from "./oneBrain";
import {
  activeSearch,
  bodyName,
  bodyNameLower,
  changesSentence,
  changesShort,
  coursesText,
  familyTree,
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

/** Pause, stop and resume; and Discard when it is stopped. */
function SearchControls({ s, onError }: { s: SearchInfo; onError(e: string | null): void }) {
  const searches = useSearch((x) => x.searches);
  const runs = useTrain((x) => x.runs);
  const ready = useApp(selectServerReady);
  const [busy, setBusy] = useState(false);
  const [rounds, setRounds] = useState("");
  const sync = getSearchSync();
  const otherRun = activeRun(runs) ?? null;
  const otherSearch = activeSearch(searches.filter((x) => x.id !== s.id)) ?? null;
  const roundsValue = rounds.trim() === "" ? null : Number(rounds);
  const roundsBad = roundsValue !== null && !(Number.isInteger(roundsValue) && roundsValue >= 1);

  const resume = async () => {
    setBusy(true);
    onError(null);
    // One thing trains at a time: stop a training brain or another search first.
    let e: string | null = null;
    if (otherRun) e = await getTrainSync().stopAndWait(otherRun.id);
    if (!e && otherSearch) e = await sync.stopAndWait(otherSearch.id);
    if (!e && !sync.resume(s.id, roundsValue)) e = "Not connected to the server.";
    setBusy(false);
    if (e) onError(e);
  };
  const blocker = otherSearch ? `${otherSearch.robot_name}'s body search` : otherRun ? `${otherRun.robot_name}'s brain` : null;
  const discard = async () => {
    if ((await ask(discardQuestion(s.robot_name, s.bodies))) !== "discard") return;
    setBusy(true);
    onError(null);
    const e = await sync.deleteSearch(s.id);
    setBusy(false);
    if (e) return onError(e);
    // The robot's brain side is shown next.
    setSide(s.robot_id, "brain");
    void refreshTraining();
  };

  if (s.status !== "stopped") {
    return (
      <>
        {s.status === "running" ? (
          <Tip text="Pause the search; Resume carries on exactly where it was">
            <button className="btn small" disabled={!ready} onClick={() => sync.pause(s.id)}>
              <PauseGlyph /> Pause
            </button>
          </Tip>
        ) : (
          <button className="btn small primary" disabled={!ready} onClick={() => sync.unpause(s.id)}>
            {Icon.play} Resume
          </button>
        )}
        <Tip text="Stop the search. Everything is kept, the middle of a round included, and it can be resumed later as if it had never stopped.">
          <button className="btn small ghost" disabled={!ready} onClick={() => sync.stop(s.id)}>
            {Icon.stop} Stop
          </button>
        </Tip>
      </>
    );
  }
  return (
    <>
      <Tip text={blocker ? `Only one thing trains at a time: this stops ${blocker} first` : "Carry on with the search exactly where it stopped"}>
        <button className="btn small primary" disabled={!ready || busy || roundsBad} onClick={() => void resume()}>
          {Icon.play} {busy ? "Stopping…" : blocker ? "Stop it and resume" : "Resume"}
        </button>
      </Tip>
      <Tip text="Stop by itself after this many more rounds. Leave it empty to keep going until you stop it.">
        <label className="rh-rounds">
          for
          <input className={`text-input mono${roundsBad ? " invalid" : ""}`} value={rounds} onChange={(e) => setRounds(e.target.value)} placeholder="any" inputMode="numeric" aria-label="Rounds before it stops" />
          more rounds
        </label>
      </Tip>
      <Tip text="Delete this body search with every body and its brain. Robots saved from it stay.">
        <button className="btn small danger-btn" disabled={!ready || busy} onClick={() => void discard()}>
          {Icon.trash} Discard
        </button>
      </Tip>
    </>
  );
}

/** The search in one panel: its status, its controls, and every body in a row. */
export function SearchPanel({ detail }: { detail: SearchDetail }) {
  const s = useLiveInfo(detail);
  const [err, setErr] = useState<string | null>(null);
  return (
    <Panel
      id="search.view"
      title="Body search"
      tip="Several bodies, each with its own brain. Every round each living body trains in turn, then all are compared on the same test; weaker bodies are retired and changed copies of better ones take their places, starting with the parent's brain. The starting design is one of them and is never retired. Click a body to watch it."
      meta={<SearchStatus detail={detail} s={s} />}
      right={<SearchControls s={s} onError={setErr} />}
      className="search-panel"
    >
      {err && <p className="note search-err">{err}</p>}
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
        const progress = v.retired === null ? roundProgress(gen, s.round, stage) : null;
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

const LIFE_COL = 64;
const LIFE_ROW = 26;
const LIFE_H = 22;
const LIFE_HEAD = 18;

/**
 * The search's history: every body it has made as a line along the rounds,
 * from the round it was made to the round it was retired, with a mark from
 * its parent. A new body takes the row of the one it replaced, so the tree is
 * as tall as the number of bodies alive at once and only ever scrolls
 * sideways. The body on screen is outlined, with the marks of its line of
 * parents.
 */
export function FamilyTreePanel({ detail }: { detail: SearchDetail }) {
  return (
    <Panel
      id="search.tree"
      title="Family tree"
      tip="Every body the search has made, along the rounds: a line runs from the round a body was made to the round it was retired. Each new body is a copy of a better one with one change (two when a mirror pair changes together) and starts with its parent's brain; the mark at its start points to its parent. Click a body to see it and watch it."
      meta={`${detail.info.living} living · ${detail.summary.variants.length} made`}
      className="tree-panel"
    >
      <FamilyTree detail={detail} />
    </Panel>
  );
}

function FamilyTree({ detail }: { detail: SearchDetail }) {
  const s = useLiveInfo(detail);
  const chosen = useSearch((x) => x.body);
  const live = useSearch((x) => x.live);
  const training = useSteadyTraining(s);
  const variants = detail.summary.variants;
  const roundsDone = detail.summary.round;
  const layout = useMemo(() => familyTree(variants, roundsDone), [variants, roundsDone]);
  const byId = useMemo(() => new Map(variants.map((v) => [v.id, v])), [variants]);
  const lineOf = useMemo(() => new Map(layout.lines.map((l) => [l.id, l])), [layout]);
  const ancestors = useMemo(() => new Set(chosen !== null ? lineage(variants, chosen) : []), [variants, chosen]);
  const n = searchSetSize(detail.summary);
  const best = roundsDone > 0 ? detail.summary.best : null;
  const w = layout.rounds * LIFE_COL;
  const h = LIFE_HEAD + layout.rows * LIFE_ROW;
  const top = (row: number) => LIFE_HEAD + row * LIFE_ROW;

  // It opens on the newest rounds and stays there as rounds are added, unless it was scrolled back.
  const scroller = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  useEffect(() => {
    const el = scroller.current;
    if (el && atEnd.current) el.scrollLeft = el.scrollWidth;
  }, [layout.rounds]);
  // A body chosen by hand whose line is out of view is brought into view, once
  // (Live's own moves and new rounds leave the scroll alone).
  const latest = useRef(layout);
  latest.current = layout;
  useEffect(() => {
    const el = scroller.current;
    const line = chosen !== null && !live ? latest.current.lines.find((l) => l.id === chosen) : undefined;
    if (!el || !line) return;
    const x1 = line.start * LIFE_COL;
    const x2 = line.end * LIFE_COL;
    if (x2 >= el.scrollLeft + LIFE_COL && x1 <= el.scrollLeft + el.clientWidth - LIFE_COL) return;
    // A living body's line ends at the newest round: back to the end, where new rounds keep it.
    el.scrollLeft = line.end >= latest.current.rounds ? el.scrollWidth : Math.max(0, x1 - LIFE_COL);
  }, [chosen, live]);

  return (
    <div
      className="tree-scroll"
      ref={scroller}
      onScroll={(e) => {
        const el = e.currentTarget;
        atEnd.current = el.scrollLeft + el.clientWidth >= el.scrollWidth - 8;
      }}
    >
      <div className="tree" style={{ width: w, height: h }}>
        {Array.from({ length: layout.rounds }, (_, i) => (
          <span key={i} className={`tree-round${i === roundsDone && s.status !== "stopped" ? " now" : ""}`} style={{ left: i * LIFE_COL, width: LIFE_COL }}>
            round {i + 1}
          </span>
        ))}
        {layout.lines.map((l) => {
          const v = byId.get(l.id)!;
          const score = latestScore(v);
          const now = training === l.id && s.status !== "stopped";
          const on = chosen === l.id;
          return (
            <Tip key={l.id} text={bodyTip(v, n)}>
              <button
                className={`life${on ? " on" : ""}${v.retired !== null ? " retired" : ""}${best === l.id ? " best" : ""}`}
                style={{ left: l.start * LIFE_COL + 2, top: top(l.row), width: (l.end - l.start) * LIFE_COL - 4, height: LIFE_H }}
                aria-current={on}
                onClick={() => getSearchSync().showBody(l.id)}
              >
                <span className="life-text">
                  {now && <i className={`run-led ${s.status}`} />}
                  <span className="life-name">{bodyName(l.id)}</span>
                  {l.end - l.start >= 2 && score && n !== null && <span className="life-score mono">{coursesText(inCourses(score.score.completion, n))}</span>}
                </span>
              </button>
            </Tip>
          );
        })}
        <svg width={w} height={h} className="tree-lines">
          {layout.lines.map((l) => {
            const p = l.parent !== null ? lineOf.get(l.parent) : undefined;
            if (!p || p.row === l.row) return null;
            // From the edge of the parent's line to the start of the child's.
            const x = l.start * LIFE_COL + 2.5;
            const down = l.row > p.row;
            const y1 = top(p.row) + (down ? LIFE_H : 0);
            const y2 = top(l.row) + (down ? 0 : LIFE_H);
            const cls = ancestors.has(l.id) ? " on" : "";
            return (
              <g key={l.id}>
                <line x1={x} y1={y1} x2={x} y2={y2} className={`tree-edge${cls}`} />
                <circle cx={x} cy={y1} r={2.5} className={`tree-dot${cls}`} />
              </g>
            );
          })}
        </svg>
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
      tip={id === 0 ? "The design the search started from. It trains like every other body and is never retired, so every round shows the best body against it." : "A body the search made: a copy of its parent with one change, trained with its parent's brain as a start."}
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
        {id === 0 ? "The design the search started from." : `Made from ${bodyNameLower(v.parent ?? 0)} ${v.born === 0 ? "at the start" : `after round ${v.born}`}. ${changesSentence(v.changes)}`}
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
 * "Save as" (a new library robot with this body and its brain), or for the
 * starting design "Save this brain" (the design's own brain from now on). A
 * robot has one brain: replacing the one it has asks first, showing both,
 * and is not possible while that brain trains.
 */
function SaveBody({ detail, id }: { detail: SearchDetail; id: number }) {
  const ready = useApp(selectServerReady);
  const toast = useApp((x) => x.toast);
  const runs = useTrain((x) => x.runs);
  const [asking, setAsking] = useState(false);
  const [name, setName] = useState(`${detail.design.name} body ${id}`);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const live = useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
  const robotName = useApp((x) => x.robots.find((r) => r.id === detail.design.id)?.name) ?? detail.design.name;
  // The design's own brain (body 0 only).
  const own = id === 0 ? brainOf(detail.design.id, runs) : null;
  const ownTraining = own !== null && own.status !== "stopped";
  // Saving a body in training takes its newest saved brain.
  const behind = live.status !== "stopped" && live.training === id ? " It is training right now, so you get its newest saved brain, which can be a few generations behind the one training." : "";
  useEffect(() => {
    setAsking(false);
    setErr(null);
    setName(`${detail.design.name} body ${id}`);
  }, [id, detail.design.name]);
  const adopt = async () => {
    let replace = false;
    if (id === 0 && own) {
      const bodyRun = runs.find((r) => r.id === detail.bodies.find((b) => b.variant === 0)?.run_id);
      const v = detail.summary.variants.find((x) => x.id === 0);
      const saved = { generation: bodyRun?.last_checkpoint ?? bodyRun?.generation ?? v?.generations ?? 0, benchmark: bodyRun?.benchmark };
      if ((await ask(replaceQuestion(robotName, own, saved))) !== "replace") return;
      replace = true;
    }
    setBusy(true);
    setErr(null);
    try {
      const res = await getSearchSync().adopt(detail.info.id, id, id === 0 ? "" : name.trim(), replace);
      // The new robot (or the design's new brain) arrives trained: show it.
      trainStore.getState().set({ runs: upsertSummary(trainStore.getState().runs, res.run) });
      await useApp.getState().refreshLibrary();
      if (replace) await refreshTraining();
      setRobot(res.robot.id);
      setSide(res.robot.id, "brain");
      getTrainSync().select(res.run.id);
      toast(id === 0 ? `${robotName} has this brain now.` : `Saved “${res.robot.name}” with its brain.`, "ok");
      setAsking(false);
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };
  if (id === 0) {
    return (
      <div style={{ marginTop: 10 }}>
        <Tip text={`Makes this brain ${robotName}'s own, with all its training in the search${own ? ", in place of the brain it has" : ""}. No new robot is made.${behind}`}>
          <button className="btn small block" disabled={!ready || busy || ownTraining} onClick={() => void adopt()}>
            {busy ? "Saving…" : "Save this brain"}
          </button>
        </Tip>
        {ownTraining && <p className="note" style={{ margin: "4px 0 0" }}>Stop {robotName}'s brain first.</p>}
        {err && <p className="note" style={{ color: "var(--danger)", margin: "4px 0 0" }}>{err}</p>}
      </div>
    );
  }
  return (
    <div style={{ marginTop: 10 }}>
      {!asking ? (
        <Tip text={`Saves this body as a new robot in the library, with its brain and all its training so far. The starting design is not changed.${behind}`}>
          <button className="btn small primary block" disabled={!ready} onClick={() => setAsking(true)}>
            Save as…
          </button>
        </Tip>
      ) : (
        <div className="field">
          <span className="label">name of the new robot</span>
          <input className="text-input" value={name} autoFocus onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && void adopt()} aria-label="Name of the new robot" />
          <div className="btn-row" style={{ marginTop: 6 }}>
            <button className="btn small primary" disabled={!ready || busy || !name.trim()} onClick={() => void adopt()}>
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
