// The robot picker: one row per saved robot with its picture, name, training
// status (the standard-test score of the brain Train would pick for it) and a
// pencil; then a dashed "New robot" (blank, or a starter not in the library).
import { useMemo, useState } from "react";
import type { RobotSpec, RunSummary } from "../../api/types";
import { useApp } from "../../state/appStore";
import { missingStarterRobots } from "../../api/presets";
import { addStarterRobot, editRobot, newBlankRobot } from "../../state/editor";
import { BENCHMARK_COURSES, pickBrainFor } from "../train/robotStatus";
import { useTrain } from "../train/trainStore";
import { Picker, PICK_ATTR, PencilGlyph, PlusGlyph } from "../../components/Picker";
import { RobotIcon } from "../../components/thumbs";

export interface RobotStatus {
  /** Share of the standard test finished, 0–1; null when not measured (or no brain). */
  share: number | null;
  /** The brain's generations, when it has a brain. */
  generation: number | null;
  hasBrain: boolean;
  training: boolean;
}

/** The figure a robot's row shows: from the brain Train would pick for it. */
export function robotStatus(robotId: string, runs: RunSummary[]): RobotStatus {
  const b = pickBrainFor(robotId, runs);
  if (!b) return { share: null, generation: null, hasBrain: false, training: false };
  const share = b.benchmark !== null && b.benchmark !== undefined && Number.isFinite(b.benchmark) ? Math.max(0, Math.min(1, b.benchmark)) : null;
  return { share, generation: b.generation, hasBrain: true, training: b.status === "running" };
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
  if (status.share === null) return <span className="st-fig quiet">{status.generation} gen</span>;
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
              const st = robotStatus(r.id, runs);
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
