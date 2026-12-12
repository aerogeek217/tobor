// The robot picker: one row per saved robot with its picture, name, a mark
// when it has a body search, its brain's standard-test score and a pencil;
// then a dashed "New robot" (blank, or a starter not in the library).
import { useMemo, useState } from "react";
import type { RobotSpec, RunSummary, SearchInfo } from "../../api/types";
import { useApp } from "../../state/appStore";
import { missingStarterRobots } from "../../api/presets";
import { addStarterRobot, editRobot, newBlankRobot } from "../../state/editor";
import { BENCHMARK_COURSES } from "../train/robotStatus";
import { brainOf, searchOf } from "../train/oneBrain";
import { useTrain } from "../train/trainStore";
import { useSearch } from "../train/searchStore";
import { Picker, PICK_ATTR, PencilGlyph, PlusGlyph } from "../../components/Picker";
import { RobotIcon } from "../../components/thumbs";

export interface RobotStatus {
  /** Share of the standard test finished, 0–1; null when not measured (or no brain). */
  share: number | null;
  /** The brain's generations, when it has a brain. */
  generation: number | null;
  hasBrain: boolean;
  /** Its brain, or its body search, trains now. */
  training: boolean;
  hasSearch: boolean;
}

/** The figures a robot's row shows: its brain's, and whether it has a body search. */
export function robotStatus(robotId: string, runs: RunSummary[], searches: SearchInfo[] = []): RobotStatus {
  const s = searchOf(robotId, searches);
  const hasSearch = s !== null;
  const searching = s?.status === "running";
  const b = brainOf(robotId, runs);
  if (!b) return { share: null, generation: null, hasBrain: false, training: searching, hasSearch };
  const share = b.benchmark !== null && b.benchmark !== undefined && Number.isFinite(b.benchmark) ? Math.max(0, Math.min(1, b.benchmark)) : null;
  return { share, generation: b.generation, hasBrain: true, training: b.status === "running" || searching, hasSearch };
}

/** "17.0" (of 32), one decimal like benchmarkText. */
export const ofThirtyTwo = (share: number) => (share * BENCHMARK_COURSES).toFixed(1);

export function StatusBar({ status }: { status: RobotStatus }) {
  if (!status.hasBrain) return <span className="st-bar empty" role="img" aria-label="No brain yet" />;
  if (status.share === null) return <span className="st-bar" role="img" aria-label={`Not measured on the standard test, ${status.generation} generations`} />;
  return (
    <span className="st-bar" role="img" aria-label={`${ofThirtyTwo(status.share)} of ${BENCHMARK_COURSES} on the standard test`}>
      <i style={{ width: `${status.share * 100}%` }} />
    </span>
  );
}

export function StatusFigure({ status }: { status: RobotStatus }) {
  if (!status.hasBrain) return <span className="st-fig" />;
  if (status.share === null) return <span className="st-fig quiet">brain {status.generation}</span>;
  return (
    <span className="st-fig">
      {ofThirtyTwo(status.share)}
      <small>/{BENCHMARK_COURSES}</small>
    </span>
  );
}

export function RobotPicker({ robot, onPick }: { robot: RobotSpec | null; onPick(id: string): void }) {
  const robots = useApp((s) => s.robots);
  const kind = useApp((s) => s.backendKind);
  const runs = useTrain((s) => s.runs);
  const searches = useSearch((s) => s.searches);
  const [newOpen, setNewOpen] = useState(false);
  // Nothing is offered until the library has loaded: before that it looks empty.
  const starters = useMemo(() => (kind === "probing" ? [] : missingStarterRobots(robots)), [kind, robots]);
  return (
    <Picker
      label={robot ? `Robot: ${robot.name}` : "Robot"}
      className="robot-pk"
      popClassName="robot-pop"
      button={
        <>
          {robot ? <RobotIcon robot={robot} width={34} height={28} /> : null}
          <span className="pk-name">{robot?.name ?? "No robot"}</span>
        </>
      }
    >
      {(close) => (
        <>
          <div className="pk-rows">
            {robots.map((r) => {
              const st = robotStatus(r.id, runs, searches);
              const on = r.id === robot?.id;
              return (
                <div key={r.id} className={`pk-row${on ? " on" : ""}`}>
                  <button
                    type="button"
                    {...PICK_ATTR}
                    className="pk-main"
                    aria-current={on}
                    onClick={() => {
                      onPick(r.id);
                      close();
                    }}
                  >
                    <RobotIcon robot={r} />
                    <span className="pk-row-name">
                      {st.training && <span className="live-dot" title="Training now" />}
                      {r.name}
                      {st.hasSearch && (
                        <span className="search-mark" title="Has a body search">
                          search
                        </span>
                      )}
                    </span>
                    <StatusBar status={st} />
                    <StatusFigure status={st} />
                  </button>
                  <button type="button" className="round-btn ghost" aria-label={`Edit ${r.name}`} title={`Edit ${r.name}`} onClick={() => void editRobot(r.id)}>
                    <PencilGlyph />
                  </button>
                </div>
              );
            })}
            {robots.length === 0 && kind !== "probing" && <p className="pk-empty">No robots yet.</p>}
          </div>
          {newOpen && starters.length > 0 ? (
            <div className="pk-new-list">
              <button type="button" {...PICK_ATTR} className="pk-new-item" autoFocus onClick={newBlankRobot}>
                <PlusGlyph /> Blank robot
              </button>
              {starters.map((r) => (
                <button key={r.id} type="button" {...PICK_ATTR} className="pk-new-item" title="A starter robot that is not in your library" onClick={() => void addStarterRobot(r)}>
                  <RobotIcon robot={r} width={34} height={24} /> {r.name}
                </button>
              ))}
            </div>
          ) : (
            <button type="button" {...PICK_ATTR} className="dashed-btn" aria-expanded={starters.length > 0 ? false : undefined} onClick={() => (starters.length > 0 ? setNewOpen(true) : newBlankRobot())}>
              <PlusGlyph size={18} /> New robot
            </button>
          )}
        </>
      )}
    </Picker>
  );
}
