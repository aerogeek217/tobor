// Play's Details palette: the robot on screen in four short groups, Body,
// Brain, Test courses and (once the attempt on screen has ended) This
// attempt. Each is a heading and label/value rows; the figures and words are
// Lab's own (the Run panel, the body panels, the end card).
import type { BodyStats, BodyVariant, EpisodeResult, EvalStats, RobotSpec } from "../../api/types";
import { bodyStats } from "../../model/body";
import { formatAmount } from "../../model/bodyCompare";
import { END_LABEL, gaitWords } from "./arenaWords";
import { newCourseSplit, type NewCourseSplit } from "./evalModel";
import { benchmarkText } from "./robotStatus";
import { formatDuration, gaitQuality } from "./runModel";
import { bodyChipName, changesShort, coursesText, inCourses, latestScore, ordinal } from "./searchModel";

export interface DetailRow {
  label: string;
  value: string;
  tip?: string;
}

export type DetailGroup =
  | { key: "body" | "brain" | "attempt"; title: string; rows: DetailRow[] }
  /** The split of the latest evaluation; null before the first. */
  | { key: "tests"; title: string; split: NewCourseSplit | null };

/** The body on screen as the palette reads it. */
export interface BodyFacts {
  name: string;
  parts: number;
  hinges: number;
  sensors: number;
  stats: Pick<BodyStats, "mass" | "width" | "height">;
  /** A changed body of a search: what changed ("sensor added"). */
  change: string | null;
  /** In a search: its latest comparison. */
  rank: { round: number; place: number; of: number; score: string } | null;
}

/** A body without a search: the robot, or the tuned body on screen when its training tunes the body (as Lab's Body panel). */
export function robotFacts(name: string, body: RobotSpec): BodyFacts {
  return { name, parts: body.parts.length, hinges: body.joints.length, sensors: body.sensors.length, stats: bodyStats(body), change: null, rank: null };
}

/** A body of a body search, from its entry (Lab's chosen-body panel); `n` is the comparison set's size. */
export function searchBodyFacts(robotName: string, v: BodyVariant, variants: readonly BodyVariant[], n: number | null): BodyFacts {
  const s = latestScore(v);
  let rank: BodyFacts["rank"] = null;
  if (s) {
    const size = s.score.n > 0 ? s.score.n : n;
    const of = variants.filter((x) => x.scores.some((y) => y.round === s.round)).length;
    rank = { round: s.round, place: s.rank, of, score: size !== null ? `${coursesText(inCourses(s.score.completion, size))} of ${size}` : `${Math.round(s.score.completion * 100)} %` };
  }
  return { name: bodyChipName(v.id, robotName), parts: v.parts, hinges: v.joints, sensors: v.sensors, stats: v.stats, change: v.id === 0 ? null : changesShort(v.changes), rank };
}

export interface PlayDetailsInput {
  body: BodyFacts;
  /** Null for a robot without a brain: the palette holds Body only. */
  brain: { generation: number; elapsedSecs: number; benchmark: number | null | undefined; evals: EvalStats[] } | null;
  /** The result of the attempt on screen once it has ended; null while it plays. */
  ended: EpisodeResult | null;
}

const secs = (s: number) => `${s.toFixed(1)} s`;

export function playDetails({ body, brain, ended }: PlayDetailsInput): DetailGroup[] {
  const b = body.stats;
  const bodyRows: DetailRow[] = [
    { label: "name", value: body.name },
    ...(body.change !== null ? [{ label: "change", value: body.change }] : []),
    ...(body.rank !== null ? [{ label: `round ${body.rank.round}`, value: `${ordinal(body.rank.place)} of ${body.rank.of} · ${body.rank.score}` }] : []),
    { label: "parts", value: String(body.parts) },
    { label: "hinges", value: String(body.hinges) },
    { label: "sensors", value: String(body.sensors) },
    { label: "mass", value: `${formatAmount(b.mass)} kg` },
    { label: "size", value: `${formatAmount(b.width)} × ${formatAmount(b.height)} m` },
  ];
  const groups: DetailGroup[] = [{ key: "body", title: "Body", rows: bodyRows }];
  if (!brain) return groups;
  groups.push({
    key: "brain",
    title: "Brain",
    rows: [
      { label: "generations", value: String(brain.generation) },
      { label: "training time", value: formatDuration(brain.elapsedSecs) },
      { label: "standard test", value: benchmarkText(brain.benchmark) ?? "—" },
    ],
  });
  groups.push({ key: "tests", title: "Test courses", split: newCourseSplit(brain.evals) });
  if (ended) {
    const rows: DetailRow[] = [{ label: "result", value: END_LABEL[ended.end] }];
    if (!ended.reached) rows.push({ label: "progress", value: `${Math.round(ended.progress * 100)} %` });
    rows.push({ label: "time", value: secs(ended.secs) });
    const gait = gaitQuality(ended);
    if (gait) for (const g of gaitWords(gait)) rows.push({ label: g.label, value: g.word, tip: `${g.title}: ${Math.round(g.value * 100)}%` });
    groups.push({ key: "attempt", title: "This attempt", rows });
  }
  return groups;
}
