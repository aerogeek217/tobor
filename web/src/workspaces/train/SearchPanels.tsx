// The body search screens on the Train tab: its entry in the brains list, the
// search view (header with controls, the chosen body's replays in the usual
// arena, "best body against your design" round by round, the family tree) and
// the chosen body's details with "Adopt this body". A body is an ordinary
// run, so watching it reuses the arena of any brain.
import { useEffect, useMemo, useRef, useState } from "react";
import type { BodyVariant, SearchDetail, SearchInfo } from "../../api/types";
import { Section } from "../../components/fields";
import { Icon } from "../../components/icons";
import { InfoTip, Tip } from "../../components/Tip";
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { openRobot } from "../../state/library";
import { bodyStats } from "../../model/body";
import { formatAmount, statLines } from "../../model/bodyCompare";
import { BodyPicture } from "./BodyPicture";
import { BudgetMeter, limitText } from "./BodySummary";
import { LearnerTag, PauseGlyph, RobotPicker, Stat } from "./TrainPanels";
import { activeRun, trainStore, useTrain } from "./trainStore";
import { upsertSummary } from "./runModel";
import { useSearch } from "./searchStore";
import { getSearchSync, getTrainSync } from "./sync";
import { ArenaCanvas, PlaybackBar } from "./Arena";
import {
  activeSearch,
  bodyName,
  bodyNameLower,
  changesSentence,
  changesShort,
  coursesText,
  inCourses,
  latestScore,
  leadCourses,
  leadWords,
  lifeText,
  lineage,
  protectedFor,
  roundSeries,
  roundText,
  stopAtText,
  searchSetSize,
  searchStatusText,
  treeLayout,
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

const SEARCH_STATUS: Record<SearchInfo["status"], string> = { running: "Searching now", paused: "Paused", stopped: "Not searching" };

const whenText = (t: number) => new Date(t * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

/** "1st", "2nd", "3rd", "4th" … */
export function ordinal(n: number): string {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${s}`;
}

// ---------------------------------------------------------------- list entry

/** One search in the brains list: where it stands in a line. */
export function SearchItem({ s, selected, showRobot }: { s: SearchInfo; selected: boolean; showRobot: boolean }) {
  const [confirm, setConfirm] = useState(false);
  const toast = useApp((x) => x.toast);
  // The test's size comes with the search; a server from before that field
  // existed leaves it out, and then it is learned from the search's detail.
  const learned = useSearch((x) => x.sizes[s.id] ?? null);
  const n = s.courses > 0 ? s.courses : learned;
  useEffect(() => {
    if (s.best !== null && !(s.courses > 0)) void getSearchSync().loadSize(s.id);
  }, [s.id, s.best, s.courses]);
  const open = async () => {
    const inLibrary = useApp.getState().robots.some((r) => r.id === s.robot_id);
    if (inLibrary && useRobotEditor.getState().history.present.id !== s.robot_id) {
      if (!(await openRobot(s.robot_id, { stay: true }))) return;
    }
    getSearchSync().select(s.id);
  };
  const active = s.status !== "stopped";
  return (
    <div className={`run-item${selected ? " open" : ""}`} onClick={() => void open()}>
      <div className="run-line">
        {active ? <span className={`run-led ${s.status}`} /> : null}
        <span className="name">
          {showRobot ? `${s.robot_name} · ` : ""}Body search · {whenText(s.created_at)}
        </span>
        {!confirm && !active && (
          <span className="acts" onClick={(e) => e.stopPropagation()}>
            <Tip text="Delete this body search with the brains of all its bodies. Bodies you adopted stay.">
              <button className="icon-btn danger" aria-label="Delete this body search" onClick={() => setConfirm(true)}>
                {Icon.trash}
              </button>
            </Tip>
          </span>
        )}
        {active && <span className={`state-chip ${s.status}`}>{s.status === "running" ? "Searching now" : "Paused"}</span>}
      </div>
      <div className="run-stats">
        <span>{roundText(s)}</span>
        {stopAtText(s) && <span>{stopAtText(s)}</span>}
        <span>
          {s.living} of {s.bodies} bodies living
        </span>
        <span className="unseen">{leadWords(s, n)}</span>
        <LearnerTag kind={s.learner} />
      </div>
      {confirm && (
        <div className="confirm" onClick={(e) => e.stopPropagation()}>
          <span>Delete this body search?</span>
          <button
            className="btn small danger-btn"
            onClick={async () => {
              const e = await getSearchSync().deleteSearch(s.id);
              if (e) toast(e, "error");
              setConfirm(false);
            }}
          >
            Delete
          </button>
          <button className="btn small ghost" onClick={() => setConfirm(false)}>
            Cancel
          </button>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- header

export function SearchHeader({ detail }: { detail: SearchDetail }) {
  const live = useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
  const searches = useSearch((x) => x.searches);
  const runs = useTrain((x) => x.runs);
  const ready = useApp(selectServerReady);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [rounds, setRounds] = useState("");
  const s = live;
  const sync = getSearchSync();
  const otherRun = activeRun(runs) ?? null;
  const otherSearch = activeSearch(searches.filter((x) => x.id !== s.id)) ?? null;
  const n = searchSetSize(detail.summary);
  const lead = leadCourses(s, n);
  const cfg = detail.summary.config;
  const training = useSteadyTraining(s);
  const trainingRun = training !== null ? detail.bodies.find((b) => b.variant === training)?.run_id : undefined;
  const stopAt = stopAtText(s);
  const trainingGen = useTrain((x) => (trainingRun ? (x.runs.find((r) => r.id === trainingRun)?.generation ?? null) : null));
  const roundsValue = rounds.trim() === "" ? null : Number(rounds);
  const roundsBad = roundsValue !== null && !(Number.isInteger(roundsValue) && roundsValue >= 1);

  const resume = async () => {
    setBusy(true);
    setErr(null);
    // One thing trains at a time: stop a training brain or another search first.
    let e: string | null = null;
    if (otherRun) e = await getTrainSync().stopAndWait(otherRun.id);
    if (!e && otherSearch) e = await sync.stopAndWait(otherSearch.id);
    if (!e && !sync.resume(s.id, roundsValue)) e = "Not connected to the server.";
    setBusy(false);
    if (e) setErr(e);
  };
  const blocker = otherSearch ? `${otherSearch.robot_name}'s body search` : otherRun ? `${otherRun.robot_name}'s brain` : null;

  return (
    <div className="run-header">
      <div className="rh-title">
        <RobotPicker />
        <span className={`status-chip ${s.status}`}>
          <i />
          {SEARCH_STATUS[s.status]}
        </span>
        <Tip text="A body search: several bodies, each with its own brain, trained side by side and compared every round. Your design is one of them.">
          <span className="tuned-tag" tabIndex={0}>
            body search
          </span>
        </Tip>
        <LearnerTag kind={s.learner} />
        {!s.robot_current && (
          <Tip text="The robot in the library was edited or deleted after this search started. The search carries on with its own copy of the design as it was.">
            <span className="earlier-tag" tabIndex={0}>
              design edited since
            </span>
          </Tip>
        )}
      </div>
      <div className="rh-controls">
        {s.status === "running" && (
          <Tip text="Pause the search; Resume carries on exactly where it was">
            <button className="btn small" disabled={!ready} onClick={() => sync.pause(s.id)}>
              <PauseGlyph /> Pause
            </button>
          </Tip>
        )}
        {s.status === "paused" && (
          <button className="btn small primary" disabled={!ready} onClick={() => sync.unpause(s.id)}>
            {Icon.play} Resume
          </button>
        )}
        {s.status !== "stopped" && (
          <Tip text="Stop the search. Everything is kept, the middle of a round included, and it can be resumed later as if it had never stopped.">
            <button className="btn small ghost" disabled={!ready} onClick={() => sync.stop(s.id)}>
              {Icon.stop} Stop the search
            </button>
          </Tip>
        )}
        {s.status === "stopped" && (
          <>
            <Tip text={blocker ? `Only one thing trains at a time: this stops ${blocker} first` : "Carry on with the search exactly where it stopped"}>
              <button className="btn small primary" disabled={!ready || busy || roundsBad} onClick={() => void resume()}>
                {Icon.play} {busy ? "Stopping…" : blocker ? "Stop it and resume this search" : "Resume the search"}
              </button>
            </Tip>
            <Tip text="Stop by itself after this many more rounds. Leave it empty to keep going until you stop it.">
              <label className="rh-rounds">
                for
                <input className={`text-input mono${roundsBad ? " invalid" : ""}`} value={rounds} onChange={(e) => setRounds(e.target.value)} placeholder="any" inputMode="numeric" aria-label="Rounds before it stops" />
                more rounds
              </label>
            </Tip>
          </>
        )}
      </div>
      {err && <p className="note" style={{ color: "var(--danger)", margin: 0, width: "100%" }}>{err}</p>}
      <div className="rh-stats">
        <Stat
          label="round"
          value={`${s.status === "stopped" ? s.round : s.round + 1}${s.stop_at_round !== null ? ` of ${s.stop_at_round}` : ""}`}
          tip={`Rounds done: ${s.round}${stopAt ? `; it ${stopAt}` : "; it runs until you stop it"}. In a round every living body trains ${cfg.stage_generations} generations, then all are compared on the same test.`}
        />
        <Stat label="now" value={s.status === "stopped" ? "nothing" : training !== null ? `${bodyNameLower(training)}${trainingGen !== null ? ` · gen ${trainingGen}` : ""}` : "comparing"} tip={searchStatusText({ status: s.status, training })} />
        <Stat label="bodies" value={`${s.living} living of ${s.bodies}`} tip={`Bodies kept alive at once: ${cfg.variants}, your design included. Retired bodies stay in the family tree.`} />
        <Stat
          label="best against design"
          value={s.best === null ? "no comparison yet" : s.best === 0 ? "design leads" : lead === null ? bodyNameLower(s.best) : `${bodyNameLower(s.best)} +${coursesText(lead)}`}
          tip={n !== null ? `In courses out of ${n}: the share of tries that reached the goal, times the number of courses, at the latest comparison.` : "The best body at the latest comparison."}
        />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- best against design

const PADC = { l: 30, r: 10, t: 8, b: 18 };
const BEST_COLOR = "#2a8fb3";
const DESIGN_COLOR = "#d96a1e";

/** "Best body against your design", round by round, in courses out of the set's size. */
export function SearchChart({ detail }: { detail: SearchDetail }) {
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
    <div className="chart">
      <div className="chart-head">
        <div className="chart-title">
          Best body against your design
          <InfoTip text={`After every round all living bodies are compared on the same new courses, each tried ${detail.summary.config.tries} times. Scores are in courses out of ${n}: the share of tries that reached the goal, times the number of courses. The design trains like every other body, so the gap is what a different body is worth at the same training.`} />
        </div>
      </div>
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
          your design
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
              <span>your design</span>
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

// ---------------------------------------------------------------- family tree

const CARD_W = 116;
const CARD_H = 118;
const COL_W = 140;
const ROW_H = 128;
const HEAD_H = 18;

function colTitle(key: number): string {
  if (key === 0) return "the design";
  if (key === 1) return "made at the start";
  return `made after round ${key - 1}`;
}

/** Every body drawn small, in columns by when it was made, with lines from parent to child. */
export function FamilyTree({ detail, chosen, onChoose }: { detail: SearchDetail; chosen: number | null; onChoose(id: number): void }) {
  const variants = detail.summary.variants;
  const layout = useMemo(() => treeLayout(variants), [variants]);
  const byId = useMemo(() => new Map(variants.map((v) => [v.id, v])), [variants]);
  const robots = useMemo(() => new Map(detail.bodies.map((b) => [b.variant, b.robot])), [detail.bodies]);
  const n = searchSetSize(detail.summary);
  const best = detail.summary.round > 0 ? detail.summary.best : null;
  const pos = (id: number) => {
    const node = layout.nodes.find((x) => x.id === id)!;
    return { x: node.col * COL_W, y: HEAD_H + node.row * ROW_H };
  };
  const colKeys = useMemo(() => [...new Set(variants.map((v) => (v.parent === null ? 0 : v.born + 1)))].sort((a, b) => a - b), [variants]);
  const w = Math.max(1, layout.cols) * COL_W;
  const h = HEAD_H + Math.max(1, layout.rows) * ROW_H;
  return (
    <div className="chart">
      <div className="chart-head">
        <div className="chart-title">
          Family tree
          <InfoTip text="Every body the search has made. Each new body is a copy of a better one with one change (two when a mirror pair changes together), and starts with its parent's brain. Faded bodies were retired at a comparison. Click a body to see it and watch it." />
        </div>
        <span className="chart-aside">
          {detail.info.living} living · {variants.length} made
        </span>
      </div>
      <div className="tree-scroll">
        <div className="tree" style={{ width: w, height: h }}>
          <svg width={w} height={h} className="tree-lines">
            {layout.edges.map((e) => {
              const a = pos(e.from);
              const b = pos(e.to);
              const x1 = a.x + CARD_W;
              const y1 = a.y + CARD_H / 2;
              const x2 = b.x;
              const y2 = b.y + CARD_H / 2;
              const mid = (x1 + x2) / 2;
              const retired = byId.get(e.to)?.retired !== null;
              return <path key={`${e.from}-${e.to}`} d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`} className={`tree-edge${retired ? " retired" : ""}`} />;
            })}
          </svg>
          {colKeys.map((k, i) => (
            <span key={k} className="tree-col-title" style={{ left: i * COL_W, width: CARD_W }}>
              {colTitle(k)}
            </span>
          ))}
          {layout.nodes.map((node) => {
            const v = byId.get(node.id)!;
            const robot = robots.get(v.id);
            const s = latestScore(v);
            const p = pos(v.id);
            return (
              <Tip key={v.id} text={`${bodyName(v.id)}: ${changesSentence(v.changes)} ${s && n !== null ? `Latest score ${coursesText(inCourses(s.score.completion, n))} of ${n}, ${ordinal(s.rank)} in round ${s.round}.` : "Not compared yet."} ${lifeText(v)}.`}>
                <button className={`tree-card${chosen === v.id ? " on" : ""}${v.retired !== null ? " retired" : ""}`} style={{ left: p.x, top: p.y, width: CARD_W, height: CARD_H }} onClick={() => onChoose(v.id)}>
                  {robot ? <BodyPicture robot={robot} height={52} /> : <span className="body-pic" style={{ height: 52 }} />}
                  <span className="tree-name">
                    {v.id === 0 ? "Your design" : `Body ${v.id}`}
                    {best === v.id && <span className="tree-badge lead">best</span>}
                  </span>
                  <span className="tree-change">{changesShort(v.changes)}</span>
                  <span className="tree-score mono">{s && n !== null ? `${coursesText(inCourses(s.score.completion, n))} of ${n}` : "not compared yet"}</span>
                </button>
              </Tip>
            );
          })}
        </div>
      </div>
    </div>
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
    <Section
      title={
        <>
          {bodyName(id)}
          <InfoTip text={id === 0 ? "The design you built. It trains like every other body and is never retired, so every round shows the best body against it." : "A body the search made: a copy of its parent with one change, trained with its parent's brain as a start."} />
        </>
      }
      right={<span className="fps">{lifeText(v)}</span>}
    >
      <BodyPicture robot={body.robot} under={id === 0 ? undefined : detail.design} height={140} rays label={`${bodyName(id)} drawn over the design`} />
      {id !== 0 && (
        <div className="body-legend">
          <span>
            <i className="sw design" /> your design
          </span>
          <span>
            <i className="sw tuned" /> {bodyNameLower(id)}
          </span>
        </div>
      )}
      <p className="note" style={{ margin: "6px 0 0" }}>
        {id === 0 ? "The design you built." : `Made from ${bodyNameLower(v.parent ?? 0)} ${v.born === 0 ? "at the start" : `after round ${v.born}`}. ${changesSentence(v.changes)}`}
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
      <AdoptBody detail={detail} id={id} />
    </Section>
  );
}

/** "Adopt this body" (a new library robot with its brain), or for the design "Keep this brain for your design". */
function AdoptBody({ detail, id }: { detail: SearchDetail; id: number }) {
  const ready = useApp(selectServerReady);
  const toast = useApp((x) => x.toast);
  const [asking, setAsking] = useState(false);
  const [name, setName] = useState(`${detail.design.name} body ${id}`);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const live = useSearch((x) => x.searches.find((s) => s.id === detail.info.id)) ?? detail.info;
  // Adopting a body in training takes its newest saved brain.
  const behind = live.status !== "stopped" && live.training === id ? " It is training right now, so you get its newest saved brain, which can be a few generations behind the one training." : "";
  useEffect(() => {
    setAsking(false);
    setErr(null);
    setName(`${detail.design.name} body ${id}`);
  }, [id, detail.design.name]);
  const adopt = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await getSearchSync().adopt(detail.info.id, id, id === 0 ? "" : name.trim());
      // The new robot (or the design's new brain) arrives trained: show it.
      trainStore.getState().set({ runs: upsertSummary(trainStore.getState().runs, res.run) });
      await useApp.getState().refreshLibrary();
      getSearchSync().select(null);
      if (id !== 0) await openRobot(res.robot.id, { stay: true });
      getTrainSync().select(res.run.id);
      toast(id === 0 ? `Your design now has this brain in its list.` : `“${res.robot.name}” is in the library with its brain.`, "info");
      setAsking(false);
    } catch (e) {
      setErr((e as Error).message);
    }
    setBusy(false);
  };
  if (id === 0) {
    return (
      <div style={{ marginTop: 10 }}>
        <Tip text={`Makes an ordinary brain of your design from this one, with all its training in the search, and lists it with the design's brains. No new robot is made.${behind}`}>
          <button className="btn small block" disabled={!ready || busy} onClick={() => void adopt()}>
            {busy ? "Keeping…" : "Keep this brain for your design"}
          </button>
        </Tip>
        {err && <p className="note" style={{ color: "var(--danger)", margin: "4px 0 0" }}>{err}</p>}
      </div>
    );
  }
  return (
    <div style={{ marginTop: 10 }}>
      {!asking ? (
        <Tip text={`Makes a new robot in the library with this body, and gives it this body's brain with all its training so far, so it arrives trained. Your design is not changed.${behind}`}>
          <button className="btn small primary block" disabled={!ready} onClick={() => setAsking(true)}>
            Adopt this body
          </button>
        </Tip>
      ) : (
        <div className="field">
          <span className="label">name of the new robot</span>
          <input className="text-input" value={name} autoFocus onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && void adopt()} aria-label="Name of the new robot" />
          <div className="btn-row" style={{ marginTop: 6 }}>
            <button className="btn small primary" disabled={!ready || busy || !name.trim()} onClick={() => void adopt()}>
              {busy ? "Adopting…" : "Adopt"}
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

// ---------------------------------------------------------------- the stage

/** The Train tab's main area while a search is selected. */
export function SearchStage({ detail }: { detail: SearchDetail }) {
  const chosen = useSearch((x) => x.body);
  const runData = useTrain((x) => x.run);
  const body = chosen !== null ? detail.bodies.find((b) => b.variant === chosen) : undefined;
  const run = runData && body && runData.detail.summary.id === body.run_id ? runData.detail : null;
  return (
    <>
      <SearchHeader detail={detail} />
      <div className="search-watch note">
        {chosen === null ? "Choose a body in the family tree to watch it." : `Watching ${bodyNameLower(chosen)}: replays of its own brain, as for any brain.`}
      </div>
      <div className="arena">{run ? <ArenaCanvas robot={run.robot} runId={run.summary.id} status={run.summary.status} /> : <div className="chart-empty">Loading the body…</div>}</div>
      <PlaybackBar />
      <div className="charts search-bottom">
        <SearchChart detail={detail} />
        <FamilyTree detail={detail} chosen={chosen} onChoose={(id) => getSearchSync().showBody(id)} />
      </div>
    </>
  );
}
