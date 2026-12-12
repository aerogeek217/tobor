// The course picker, in the arena's header (Lab) and on the arena (Play): it
// chooses what the arena plays, not what is trained. A pill with the chosen
// course (a small thumbnail and its name, or the dice and "Random terrain")
// that opens every saved course as a tile with its result for the brain on
// screen, random terrain, new courses, and "Try them all". Picking a tile
// plays it in the arena at once. The pencil beside it edits the chosen saved
// course. The random-terrain controls show
// under the arena (Lab) or in the side column (Play) while it is chosen.
import { useMemo } from "react";
import type { CourseSpec } from "../../api/types";
import { useApp, selectServerReady } from "../../state/appStore";
import { RANDOM_TERRAIN } from "../../state/selections";
import { addStarterCourse, editCourse, newBlankCourse } from "../../state/editor";
import { missingStarterCourses } from "../../api/presets";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { DiceGlyph, EditButton, Picker, PICK_ATTR, PlusGlyph } from "../../components/Picker";
import { CourseThumb } from "../../components/thumbs";
import { endClass, outcomeLine } from "../train/Arena";
import { useArena } from "../train/arenaStore";
import { useTrain } from "../train/trainStore";
import { cancelBatch, chooseCourse, setRandom, tryEverySavedCourse, useRandomTerrain, useShownCourseId, useTryAll } from "../train/courseChoice";
import { batchFor, shortTileLine, tileResult, type TileResult } from "../train/tiles";

/** The full words of a result, for tooltips and screen readers. */
function resultWords(r: TileResult & { kind: "result" }): string {
  const src =
    r.source === "try"
      ? `One try with generation ${r.generation ?? "—"} (Try them all)`
      : `Evaluation at generation ${r.generation}: ${r.finished} of ${r.tries} tries reached the goal; the outcome is the first try`;
  return `${outcomeLine(r.result)}. ${src}.`;
}

function ResultLine({ r }: { r: TileResult | null }) {
  if (!r) return null;
  if (r.kind === "pending") return <span className="tile-result" aria-label="Trying"><span className="spinner" /></span>;
  if (r.kind === "failed") return <span className="tile-result bad" title={r.error}>failed</span>;
  const words = resultWords(r);
  return (
    <span className={`tile-result ${endClass(r.result.end)}`} title={words} aria-label={words} role="img">
      <i />
      <span className="tile-result-text mono">{shortTileLine(r)}</span>
    </span>
  );
}

function CourseTile({ c, on, result, onPick }: { c: CourseSpec; on: boolean; result: TileResult | null; onPick(): void }) {
  return (
    <button type="button" {...PICK_ATTR} className={`tile${on ? " on" : ""}`} aria-current={on} onClick={onPick}>
      <CourseThumb course={c} />
      <span className="tile-name">{c.name}</span>
      <ResultLine r={result} />
    </button>
  );
}

/** "Try them all": one try of the brain on screen, at the generation on screen, on each saved course. */
function TryAllButton() {
  const ready = useApp(selectServerReady);
  const courses = useApp((s) => s.courses);
  const run = useTrain((s) => s.run?.detail ?? null);
  const held = useArena((s) => s.generation);
  const batch = batchFor(useTryAll((s) => s.batch), run, held);
  const done = batch ? batch.rows.filter((r) => r.result || r.error).length : 0;
  const reached = batch ? batch.rows.filter((r) => r.result?.reached).length : 0;
  const canTry = ready && !!run && courses.length > 0 && !batch?.running;
  return (
    <span className="try-all">
      <Tip text={`One try on each saved course, exactly as it is, with the generation on screen. The results go on the tiles.${batch && batch.generation !== null ? ` These are from generation ${batch.generation}.` : ""}`}>
        <button type="button" className="pill small quiet" disabled={!canTry} onClick={() => void tryEverySavedCourse()}>
          {batch ? (batch.running ? `Trying ${done}/${batch.rows.length}…` : `Reached ${reached}/${batch.rows.length} · again`) : "Try them all"}
        </button>
      </Tip>
      {batch && !batch.running && (
        <button type="button" className="icon-btn" aria-label="Clear the results" title="Clear the results" onClick={cancelBatch}>
          ×
        </button>
      )}
    </span>
  );
}

function NewCourseItems({ close }: { close(): void }) {
  const courses = useApp((s) => s.courses);
  const kind = useApp((s) => s.backendKind);
  const starters = useMemo(() => (kind === "probing" ? [] : missingStarterCourses(courses)), [kind, courses]);
  return (
    <div className="course-new">
      <button
        type="button"
        className="pk-new-item"
        onClick={() => {
          close();
          newBlankCourse();
        }}
      >
        <PlusGlyph /> New course
      </button>
      {starters.map((c) => (
        <button
          key={c.id}
          type="button"
          className="pk-new-item"
          title="A starter course that is not in your library"
          onClick={() => {
            close();
            void addStarterCourse(c);
          }}
        >
          <CourseThumb course={c} width={60} height={22} /> {c.name}
        </button>
      ))}
    </div>
  );
}

export function CoursePicker({ tryAll = true, align = "left" }: { tryAll?: boolean; align?: "left" | "right" }) {
  const courses = useApp((s) => s.courses);
  const shownId = useShownCourseId();
  const run = useTrain((s) => s.run?.detail ?? null);
  const held = useArena((s) => s.generation);
  const batch = useTryAll((s) => s.batch);
  const course = courses.find((c) => c.id === shownId) ?? null;
  const random = shownId === RANDOM_TERRAIN;
  const name = random ? "Random terrain" : (course?.name ?? "—");
  const face = random ? (
    <>
      <span className="course-face dice">
        <DiceGlyph size={20} />
      </span>
      <span className="pk-name">{name}</span>
    </>
  ) : (
    <>
      <span className="course-face">{course && <CourseThumb course={course} width={46} height={22} />}</span>
      <span className="pk-name">{name}</span>
    </>
  );
  return (
    <>
      <Picker label={`Course: ${name}`} className="course-pk" popClassName="course-pop" button={face} align={align}>
        {(close) => {
          const pick = (id: string) => {
            chooseCourse(id);
            close();
          };
          return (
            <>
              <div className="tile-grid" role="group" aria-label="Courses">
                {courses.map((c) => (
                  <CourseTile key={c.id} c={c} on={c.id === shownId} result={tileResult(c.id, run, held, batch)} onPick={() => pick(c.id)} />
                ))}
                <button type="button" {...PICK_ATTR} className={`tile dashed${random ? " on" : ""}`} aria-current={random} onClick={() => pick(RANDOM_TERRAIN)}>
                  <DiceGlyph />
                  <span>Random terrain</span>
                </button>
              </div>
              <div className="course-foot">
                <NewCourseItems close={close} />
                <span className="spacer" />
                {tryAll && <TryAllButton />}
              </div>
            </>
          );
        }}
      </Picker>
      <EditButton name={course && !random ? course.name : "the course"} disabled={!course || random} onClick={() => course && void editCourse(course.id)} />
    </>
  );
}

/** Random terrain: how hard, and another piece. Shown only while random terrain is the chosen course. */
export function RandomTerrainControls({ className = "" }: { className?: string }) {
  const shownId = useShownCourseId();
  const random = useRandomTerrain();
  if (shownId !== RANDOM_TERRAIN) return null;
  return (
    <div className={`random-controls ${className}`}>
      <span className="label">
        difficulty <b className="mono">{random.difficulty.toFixed(2)}</b>
      </span>
      <input type="range" min={0} max={1} step={0.01} value={random.difficulty} aria-label="Difficulty" onChange={(e) => setRandom({ difficulty: Number(e.target.value) }, true)} />
      <Tip text="Another piece of terrain made up on the spot, of the kinds this brain practises on">
        <button type="button" className="pill small" onClick={() => setRandom({ seed: Math.floor(Math.random() * 1_000_000) })}>
          {Icon.dice} Another one
        </button>
      </Tip>
    </div>
  );
}
