// Train, Pause and Stop answer at once: a click makes the robot wait, here,
// before anything is sent, and every user of `useTrainingControls` (Play and
// Lab alike) sees the same wait. It ends when the robot's training changes
// from what it was at the click, when the command could not be sent or the
// server answers with an error, or after `WAIT_LIMIT_MS` with "No answer from
// the server." (trainingGroupModel.ts decides; this keeps the time.) The
// errors of the training section are kept here too, per robot.
import { create } from "zustand";
import { ws } from "../../state/appStore";
import { activeRun, trainStore } from "./trainStore";
import { searchStore } from "./searchStore";
import { trainingOf } from "./oneBrain";
import { NO_ANSWER, WAIT_LIMIT_MS, trainingKey, waitEnd, type TrainingNow, type Wait, type WaitKind } from "./trainingGroupModel";

interface WaitState {
  /** What each robot waits for, by robot id. */
  waits: Record<string, Wait>;
  /** The training section's error for each robot, by robot id. */
  errors: Record<string, string>;
}

export const useTrainingWait = create<WaitState>()(() => ({ waits: {}, errors: {} }));

/** A robot's training now, from the lists. */
function trainingNow(robotId: string): TrainingNow {
  const runs = trainStore.getState().runs;
  const t = trainingOf(robotId, runs, searchStore.getState().searches, activeRun(runs));
  return { status: t.status, key: trainingKey(t) };
}

const timers = new Map<string, ReturnType<typeof setTimeout>>();

/** The robot waits for the server, from now: call it in the click, before anything is sent. */
export function beginWait(robotId: string, kind: WaitKind): void {
  watch();
  const w: Wait = { kind, from: trainingNow(robotId).key, since: Date.now() };
  const { waits, errors } = useTrainingWait.getState();
  const rest = { ...errors };
  delete rest[robotId];
  useTrainingWait.setState({ waits: { ...waits, [robotId]: w }, errors: rest });
  clearTimeout(timers.get(robotId));
  timers.set(
    robotId,
    setTimeout(() => {
      if (useTrainingWait.getState().waits[robotId] === w) endWait(robotId, NO_ANSWER);
    }, WAIT_LIMIT_MS),
  );
}

/** The wait is over; with `error`, the training section shows it. */
export function endWait(robotId: string, error: string | null = null): void {
  clearTimeout(timers.get(robotId));
  timers.delete(robotId);
  const { waits, errors } = useTrainingWait.getState();
  const rest = { ...waits };
  delete rest[robotId];
  useTrainingWait.setState({ waits: rest, errors: error ? { ...errors, [robotId]: error } : errors });
}

/** Show or clear the training section's error for a robot. */
export function setTrainingError(robotId: string, error: string | null): void {
  const errors = { ...useTrainingWait.getState().errors };
  if (error) errors[robotId] = error;
  else delete errors[robotId];
  useTrainingWait.setState({ errors });
}

let watching = false;
/** Ends the waits that are answered: a change of a robot's training, or an error from the server (shown as errors are, by the shell). */
function watch(): void {
  if (watching) return;
  watching = true;
  const check = () => {
    const waits = useTrainingWait.getState().waits;
    const now = Date.now();
    for (const [robotId, w] of Object.entries(waits)) if (waitEnd(w, trainingNow(robotId), now) === "answered") endWait(robotId);
  };
  trainStore.subscribe((s, p) => s.runs !== p.runs && check());
  searchStore.subscribe((s, p) => s.searches !== p.searches && check());
  ws.on("error", (m) => {
    if (m.request_id !== null) return;
    for (const robotId of Object.keys(useTrainingWait.getState().waits)) endWait(robotId);
  });
}
