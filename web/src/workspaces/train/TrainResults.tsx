// Train results in plain words, three groups:
//   1. Courses it practises on (generated terrain, and each ticked saved course);
//   2. New terrain (never practised): headline, four difficulty bars, all-difficulties line;
//   3. Saved courses it has not practised on.
// Clicking a saved-course row shows that course in the arena. Also: the
// arena's course picker and a collapsible "How training works".
import { memo } from "react";
import type { CourseScore, EvalStats, GenStats, RunDetail } from "../../api/types";
import { Icon } from "../../components/icons";
import { Section } from "../../components/fields";
import { useApp } from "../../state/appStore";
import { useCourseEditor } from "../../state/courseStore";
import { binLabel, difficultyBins, evalAt, headlineValidation, pct } from "./runModel";
import { courseListScore, courseSplit, courseTally, setTries, setWords, splitWords, tallyWords } from "./tries";
import { practiceIds } from "./configForm";
import { useTrain } from "./trainStore";
import { randomSeed, updateArena, useArena } from "./arenaStore";
import { currentCourseChoice, useCurrentCourse } from "./currentCourse";
import { openCourse } from "../../state/library";
import { InfoTip, Tip } from "../../components/Tip";
import { endClass, outcomeLine } from "./Arena";

/**
 * Make a saved course current (as clicking it in the library would) and watch
 * it with the brain an evaluation measured, when that brain was saved.
 */
async function watch(courseId: string, ev: EvalStats | null, checkpoints: number[]) {
  if (!(await openCourse(courseId, { stay: true }))) return;
  const g = ev && checkpoints.includes(ev.generation) ? ev.generation : null;
  updateArena({ course: currentCourseChoice(), generation: g, follow: g === null && useArena.getState().follow });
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
  return (
    <Tip text={courseTriesTip(score, tally)}>
      {button}
    </Tip>
  );
}

/** Row tip with several tries: what the outcome and the replay are, and how the others went. */
export function courseTriesTip(score: CourseScore, tally: { finished: number; tries: number }): string {
  return `${tally.finished} of ${tally.tries} tries reached the goal. The outcome shown, and the replay, are the first try, made with nothing changed: ${outcomeLine(score.result).toLowerCase()}. The other ${tally.tries - 1} tries ran with slightly different motor strength, grip and sensor noise.`;
}

/** Above a list of saved courses scored with several tries. */
function TriesNote({ scores, top = 0 }: { scores: CourseScore[]; top?: number }) {
  const tries = Math.max(1, ...scores.map((s) => courseTally(s).tries));
  if (tries <= 1) return null;
  return (
    <p className="note" style={{ marginTop: top, marginBottom: 6 }}>
      Each course was tried {tries} times. The outcome on the right, and the replay, are the first try.
    </p>
  );
}

/** The evaluation to describe: chart hover, else the generation picked in the arena, else the latest. */
function useShownEval(evals: EvalStats[]): EvalStats | null {
  const hoverGen = useTrain((s) => s.hoverGen);
  const arenaGen = useArena((s) => s.generation);
  return evalAt(evals, hoverGen ?? arenaGen);
}

// ---------------------------------------------------------------- 1. practice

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
    <Section
      title={
        <>
          Courses it practises on
          <InfoTip text="How the best brain does on what it practises on, measured every few generations. A saved course can be tried several times; the replay shows the first try. Click a saved course to watch it." />
        </>
      }
      right={ev ? <span className="fps">generation {ev.generation}</span> : null}>
      {!generated && ids.length > 0 && head && (
        <div className="unseen-head">
          <span className="big">{pct(head.share)}</span>
          <span className="sub">{head.words}</span>
        </div>
      )}
      {ids.length > 0 && <TriesNote scores={scores} top={!generated && head ? 10 : 0} />}
      <div className="test-table" style={{ marginTop: !generated && head && head.tries <= 1 ? 10 : 0 }}>
        {generated && (
          <div className="test-row">
            <span className="name">Generated terrain · fresh every generation</span>
            <span className="end-chip">{lastGen ? `finishes ${pct(lastGen.champion_completion)} · difficulty ${lastGen.difficulty.toFixed(2)}` : "starting…"}</span>
          </div>
        )}
        {ids.map((id) => {
          const c = library.find((x) => x.id === id);
          const score = scores.find((s) => s.course_id === id) ?? null;
          return (
            <CourseRow
              key={id}
              id={id}
              name={c?.name ?? score?.name ?? id}
              score={score}
              watching={current?.kind === "library" && current.id === id}
              onWatch={() => watch(id, ev, run.checkpoints)}
            />
          );
        })}
      </div>

    </Section>
  );
});

// ---------------------------------------------------------------- 2. new terrain

export const NewTerrainSection = memo(function NewTerrainSection({ run }: { run: RunDetail }) {
  const ev = useShownEval(run.evals);
  const savedOnly = run.config.courses_per_gen === 0;
  if (!ev) {
    return (
      <Section title="New terrain · never practised">
        <p className="note" style={{ marginTop: 0 }}>Not tested yet.</p>
      </Section>
    );
  }
  const { score, trainedRange } = headlineValidation(ev);
  const bins = difficultyBins(ev, run.config.terrain.max_difficulty);
  let level: number | null = null;
  for (const g of run.gens) if (g.generation <= ev.generation) level = g.difficulty;
  const all = ev.validation;
  const tries = setTries(score);
  const split = courseSplit(score);
  const triesTip =
    tries > 1
      ? ` Each course is tried ${tries} times: once exactly as it is, and the other times with slightly different motor strength, grip and sensor noise. The figure is the share of all those tries that reached the goal.`
      : "";
  return (
    <Section
      title={
        <>
          New terrain · never practised
          <InfoTip
            text={
              (savedOnly
                ? "It only practises on saved courses. This shows how well what it learned there carries over to generated terrain it has never seen."
                : trainedRange
                  ? `Generated courses it has never practised on, up to the difficulty it has reached${level !== null ? ` (${level.toFixed(2)})` : ""}. This can read higher than practice: practice is always at the hardest level reached so far; these are at levels it has already mastered.`
                  : "Generated courses it has never practised on, of every difficulty.") + triesTip
            }
          />
        </>
      }
      right={<span className="fps">generation {ev.generation}</span>}
    >
      <div className={`unseen-head${savedOnly ? " secondary" : ""}`}>
        <span className="big">{pct(score.completion)}</span>
        <span className="sub">{setWords(score, "new courses")}</span>
      </div>
      {split && (
        <Tip text={`Of the ${split.n} new courses: ${split.always} reached the goal at every one of the ${tries} tries, ${split.sometimes} at some of them, and ${split.never} at none.`}>
          <p className="note mono" style={{ marginTop: 4, marginBottom: 0 }} tabIndex={0}>
            {splitWords(split)}
          </p>
        </Tip>
      )}
      {bins ? (
        <>
          <div className="bins">
            {bins.map((b, i) => (
              <div key={i} className="bin">
                <span className={`bin-bar${!savedOnly && level !== null && b.lo >= level + 1e-6 ? " beyond" : ""}`}>
                  <i style={{ height: `${Math.round(b.completion * 100)}%` }} />
                </span>
                <span>
                  <b>{binLabel(b)}</b>
                </span>
                <span>{["easiest", "easy", "hard", "hardest"][i] ?? `${b.lo.toFixed(2)}–${b.hi.toFixed(2)}`}</span>
              </div>
            ))}
          </div>
          {trainedRange && !savedOnly && (
            <p className="note">
              Every difficulty: {setTries(all) > 1 ? `${pct(all.completion)} ${setWords(all, "courses")}` : `${Math.round(all.completion * all.n)} of ${all.n} (${pct(all.completion)})`}
            </p>
          )}
        </>
      ) : (
        <p className="note">No difficulty breakdown for this brain.</p>
      )}

    </Section>
  );
});

// ---------------------------------------------------------------- 3. held-out saved courses

export const HeldOutSection = memo(function HeldOutSection({ run }: { run: RunDetail }) {
  const ev = useShownEval(run.evals);
  const current = useArena((s) => s.course);
  const courses = ev?.test_courses ?? [];
  return (
    <Section
      title={
        <>
          Saved courses it has not practised on
          <InfoTip text="Saved courses left unticked when this brain was started: held out to test it. A course can be tried several times; the replay shows the first try. Click one to watch it." />
        </>
      }
      collapsible
      right={ev ? <span className="fps">generation {ev.generation}</span> : null}>
      {!ev && <p className="note" style={{ marginTop: 0 }}>Not tested yet.</p>}
      {ev && courses.length === 0 && <p className="note" style={{ marginTop: 0 }}>None: it practises on every saved course.</p>}
      {courses.length > 0 && <TriesNote scores={courses} />}
      {courses.length > 0 && (
        <div className="test-table">
          {courses.map((c, i) => (
            <CourseRow
              key={c.course_id ?? i}
              id={c.course_id ?? String(i)}
              name={c.name}
              score={c}
              watching={current?.kind === "library" && current.id === c.course_id}
              onWatch={() => c.course_id && watch(c.course_id, ev, run.checkpoints)}
            />
          ))}
        </div>
      )}
    </Section>
  );
});

// ---------------------------------------------------------------- arena course

/**
 * "Watch it on": the current course (the library's), or Train's own
 * "New generated terrain" override. Picking a saved course here is the same
 * act as clicking it in the library.
 */
export const ArenaCourseSection = memo(function ArenaCourseSection({ run }: { run: RunDetail }) {
  const library = useApp((s) => s.courses);
  const choice = useArena((s) => s.course);
  const current = useCurrentCourse();
  const currentId = useCourseEditor((s) => s.history.present.id);
  const ids = practiceIds(run.config, library);
  const practised = library.filter((c) => ids.includes(c.id));
  const held = library.filter((c) => !ids.includes(c.id));
  const gen = choice?.kind === "generated" ? choice : null;
  const canGenerate = run.config.courses_per_gen > 0;

  const onSelect = async (v: string) => {
    if (v === "generated") {
      updateArena({ course: { kind: "generated", difficulty: Number(run.summary.difficulty.toFixed(2)), seed: randomSeed() } });
      return;
    }
    if (await openCourse(v, { stay: true })) updateArena({ course: currentCourseChoice() });
  };

  return (
    <Section title="Watch it on">
      <div className="row" style={{ justifyContent: "flex-start", gap: 6 }}>
        <select className="text-input" value={gen ? "generated" : currentId} onChange={(e) => void onSelect(e.target.value)}>
          {!library.some((c) => c.id === currentId) && <option value={currentId}>{current.name || "Untitled"} (unsaved)</option>}
          {practised.length > 0 && (
            <optgroup label="Practised on">
              {practised.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </optgroup>
          )}
          {held.length > 0 && (
            <optgroup label="Not practised on">
              {held.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </optgroup>
          )}
          {canGenerate && (
            <optgroup label="Other">
              <option value="generated">New generated terrain…</option>
            </optgroup>
          )}
        </select>
        {!gen && current.unsaved && (
          <Tip text="Shown as it is in the Courses editor, including edits you have not saved">
            <span className="role-chip unsaved-chip">unsaved edits</span>
          </Tip>
        )}
      </div>
      {gen && (
        <div className="gen-controls">
          <div className="field">
            <span className="label">
              difficulty <b className="mono">{gen.difficulty.toFixed(2)}</b>
            </span>
            <input type="range" min={0} max={1} step={0.01} value={gen.difficulty} onChange={(e) => updateArena({ course: { ...gen, difficulty: Number(e.target.value) } }, true)} />
          </div>
          <Tip text="Another piece of terrain made up on the spot, of the kinds it practises on">
            <button className="btn small" style={{ marginTop: 8 }} onClick={() => updateArena({ course: { ...gen, seed: randomSeed() } })}>
              {Icon.dice} Another one
            </button>
          </Tip>
        </div>
      )}
    </Section>
  );
});

