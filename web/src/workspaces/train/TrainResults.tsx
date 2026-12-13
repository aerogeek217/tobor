// Train's Lab panels about results: the latest evaluation as a table, new
// courses over training, by difficulty, its training courses, its saved
// test courses.
// Clicking a saved-course row shows that course in the arena.
import { memo, useMemo } from "react";
import type { CourseScore, EvalStats, GenStats, RunDetail } from "../../api/types";
import { Panel } from "../../components/Panel";
import { useApp } from "../../state/appStore";
import { binLabel, difficultyBins, evalAt, pct } from "./runModel";
import { courseListScore, courseTally, evalTries, tallyWords } from "./tries";
import { practiceIds } from "./configForm";
import { useTrain } from "./trainStore";
import { requestReplay, useArena } from "./arenaStore";
import { chooseCourse } from "./courseChoice";
import { Tip } from "../../components/Tip";
import { endClass, outcomeLine } from "./Arena";
import { evalTableRows, newCoursesOverTraining, savedTestRows } from "./evalModel";
import { LineChart, type Series } from "./Charts";
import { generationDomain } from "./chartMath";

/** Watch a saved course (it becomes the chosen course) with the brain an evaluation measured, when that brain was saved. */
function watch(courseId: string, ev: EvalStats | null, checkpoints: number[]) {
  const g = ev && checkpoints.includes(ev.generation) ? ev.generation : null;
  const a = useArena.getState();
  a.set({ generation: g, follow: g === null && a.follow });
  const before = useArena.getState().course;
  chooseCourse(courseId);
  // The same course: play the generation picked.
  if (useArena.getState().course === before) requestReplay();
}

function CourseRow({ id, name, score, onWatch, watching }: { id: string; name: string; score: CourseScore | null; onWatch(): void; watching: boolean }) {
  const tally = score ? courseTally(score) : null;
  const tries = tally ? tallyWords(tally) : null;
  const button = (
    <button key={id} className={`test-row as-button${watching ? " on" : ""}`} onClick={onWatch}>
      {tally && tries ? (
        <span style={{ minWidth: 0 }}>
          <span className="name" style={{ display: "block" }}>
            {name}
          </span>
          <span className="gait-item mono" style={{ display: "flex", fontSize: 10, marginTop: 1 }}>
            <span className="gait-bar">
              <i style={{ width: `${Math.round((tally.finished / tally.tries) * 100)}%` }} />
            </span>
            {tries}
          </span>
        </span>
      ) : (
        <span className="name">{name}</span>
      )}
      {score ? <span className={`end-chip ${endClass(score.result.end)}`}>{outcomeLine(score.result)}</span> : <span className="end-chip">not measured yet</span>}
    </button>
  );
  if (!score || !tally || !tries) return button;
  return <Tip text={courseTriesTip(score, tally)}>{button}</Tip>;
}

/** Row tip with several tries: what the outcome and the attempt in the arena are, and how the others went. */
export function courseTriesTip(score: CourseScore, tally: { finished: number; tries: number }): string {
  return `${tally.finished} of ${tally.tries} tries reached the goal. Shown here and in the arena: the first try, with nothing changed (${outcomeLine(score.result).toLowerCase()}). The other ${tally.tries - 1} vary motor strength, grip and sensor noise.`;
}

/** For a panel's tooltip: how a list of saved courses was tried. */
function triesTip(scores: CourseScore[]): string {
  const tries = Math.max(1, ...scores.map((s) => courseTally(s).tries));
  return tries > 1 ? ` ${tries} tries per course; the outcome shown is the first try.` : "";
}

/** The evaluation to describe: chart hover, else the generation picked in the arena, else the latest. */
function useShownEval(evals: EvalStats[]): EvalStats | null {
  const hoverGen = useTrain((s) => s.hoverGen);
  const arenaGen = useArena((s) => s.generation);
  return evalAt(evals, hoverGen ?? arenaGen);
}

// ---------------------------------------------------------------- latest evaluation

export const EvalTablePanel = memo(function EvalTablePanel({ run }: { run: RunDetail }) {
  const ev = run.evals.at(-1) ?? null;
  const rows = ev ? evalTableRows(ev, run.config.courses_per_gen > 0) : [];
  const tries = ev ? evalTries(ev) : 1;
  return (
    <Panel
      id="train.eval"
      title="Latest evaluation"
      meta={ev ? `brain ${ev.generation} · ${tries} ${tries === 1 ? "try" : "tries"} per course` : "not yet"}
      tip="The best brain on test courses (generated: up to the difficulty reached in training, every difficulty, and the standard test of 32) and on saved courses. Share: tries that reached the goal. Every time and at least once count courses."
    >
      {rows.length === 0 ? (
        <p className="panel-empty mono">—</p>
      ) : (
        <table className="eval-table mono">
          <thead>
            <tr>
              <th scope="col">set</th>
              <th scope="col">courses</th>
              <th scope="col">share</th>
              <th scope="col">every time</th>
              <th scope="col">at least once</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <th scope="row">{r.label}</th>
                <td>{r.n}</td>
                <td>{pct(r.share)}</td>
                <td>{r.always}</td>
                <td>{r.ever}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Panel>
  );
});

// ---------------------------------------------------------------- new courses over training

export const NewCoursesPanel = memo(function NewCoursesPanel({ run, version, onPick }: { run: RunDetail; version: number; onPick?(g: number): void }) {
  const data = useMemo(() => newCoursesOverTraining(run.evals), [run.evals]);
  const n = data.n || 32;
  const lastGen = Math.max(run.summary.generation, data.points.at(-1)?.generation ?? 0);
  const xDomain = useMemo<[number, number]>(() => generationDomain(lastGen), [lastGen]);
  const series = useMemo<Series[]>(() => {
    const pts = data.points;
    const band = pts.some((p) => p.hi > p.lo) ? [pts.map((p, i) => ({ i, x: p.generation, lo: p.lo, hi: p.hi }))] : undefined;
    return [
      {
        key: "courses",
        label: data.source === "standard" ? "standard test" : "every difficulty",
        color: "#62c6e3",
        markers: pts.length < 40,
        n: pts.length,
        x: (i) => pts[i].generation,
        y: (i) => pts[i].value,
        format: (v) => v.toFixed(1),
        band,
      },
    ];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, data]);
  return (
    <Panel
      id="train.newcourses"
      title="Test courses completed"
      meta={`of ${n}${data.source === "all" ? " · every difficulty" : ""}`}
      tip="Test courses finished, of the standard test's 32, at each evaluation. Line: share of tries × courses. Band: from courses finished every time to courses finished at least once. Click to watch the best brain from that point."
    >
      <LineChart bare title="Test courses completed" series={series} xDomain={xDomain} yDomain={[0, n]} yTicks={[0, n / 2, n]} yFormat={(v) => String(Math.round(v))} version={version} onPick={onPick} empty={<>—</>} marks={run.config_changes} />
    </Panel>
  );
});

// ---------------------------------------------------------------- by difficulty

const BIN_NAMES = ["easiest", "easy", "hard", "hardest"];

export const ByDifficultyPanel = memo(function ByDifficultyPanel({ run }: { run: RunDetail }) {
  const ev = useShownEval(run.evals);
  const bins = ev ? difficultyBins(ev, run.config.terrain.max_difficulty) : null;
  const tries = ev ? evalTries(ev) : 1;
  let level: number | null = null;
  if (ev) for (const g of run.gens) if (g.generation <= ev.generation) level = g.difficulty;
  const per = bins ? Math.max(...bins.map((b) => b.total)) : 0;
  return (
    <Panel
      id="train.bins"
      title="By difficulty"
      meta={bins && ev ? `brain ${ev.generation} · ${per} courses each${tries > 1 ? ` · ${tries} tries` : ""}` : null}
      tip="Generated test courses in four equal bands of difficulty. Dimmed: past the difficulty reached in training. Figure: share of tries that reached the goal."
    >
      {!bins ? (
        <p className="panel-empty mono">—</p>
      ) : (
        <div className="diff-bars mono">
          {bins.map((b, i) => (
            <div key={i} className={`diff-row${run.config.courses_per_gen > 0 && level !== null && b.lo >= level + 1e-6 ? " beyond" : ""}`}>
              <span className="diff-name">{BIN_NAMES[i] ?? `${b.lo.toFixed(2)}–${b.hi.toFixed(2)}`}</span>
              <span className="diff-track">
                <i style={{ width: `${Math.round(b.completion * 100)}%` }} />
              </span>
              <span className="diff-fig">{binLabel(b)}</span>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
});

// ---------------------------------------------------------------- practice

export const PracticeSection = memo(function PracticeSection({ run }: { run: RunDetail }) {
  const library = useApp((s) => s.courses);
  const current = useArena((s) => s.course);
  const ev = useShownEval(run.evals);
  const generated = run.config.courses_per_gen > 0;
  const ids = practiceIds(run.config, library);
  const scores = ev?.practice_courses ?? [];
  const lastGen: GenStats | undefined = run.gens.at(-1);
  const head = courseListScore(scores);
  return (
    <Panel
      id="train.practice"
      title="Training courses"
      meta={ev ? `brain ${ev.generation}${head && !generated ? ` · ${pct(head.share)}` : ""}` : null}
      tip={`The best brain on its training courses, at the latest evaluation. Click a saved course to watch it.${triesTip(scores)}`}
    >
      <div className="test-table">
        {generated && (
          <div className="test-row">
            <span className="name">Generated terrain</span>
            <span className="end-chip">{lastGen ? `finishes ${pct(lastGen.champion_completion)} · difficulty ${lastGen.difficulty.toFixed(2)}` : "starting…"}</span>
          </div>
        )}
        {ids.map((id) => {
          const c = library.find((x) => x.id === id);
          const score = scores.find((s) => s.course_id === id) ?? null;
          return <CourseRow key={id} id={id} name={c?.name ?? score?.name ?? id} score={score} watching={current?.kind === "library" && current.id === id} onWatch={() => watch(id, ev, run.checkpoints)} />;
        })}
      </div>
    </Panel>
  );
});

// ---------------------------------------------------------------- held-out saved courses

export const HeldOutSection = memo(function HeldOutSection({ run }: { run: RunDetail }) {
  const library = useApp((s) => s.courses);
  const ev = useShownEval(run.evals);
  const current = useArena((s) => s.course);
  const courses = ev?.test_courses ?? [];
  const rows = savedTestRows(run.config, library, ev);
  const head = courseListScore(courses);
  return (
    <Panel
      id="train.heldout"
      title="Saved test courses"
      meta={ev ? `brain ${ev.generation}${head ? ` · ${pct(head.share)}` : ""}` : null}
      tip={`Saved courses set to Test. Click one to watch it.${triesTip(courses)}`}
      defaultOpen={false}
    >
      {rows.length === 0 && <p className="panel-empty mono">none</p>}
      {rows.length > 0 && (
        <div className="test-table">
          {rows.map((r) => (
            <CourseRow
              key={r.key}
              id={r.key}
              name={r.name}
              score={r.score}
              watching={current?.kind === "library" && current.id === r.id}
              onWatch={() => r.id && watch(r.id, ev, run.checkpoints)}
            />
          ))}
        </div>
      )}
    </Panel>
  );
});
