// The top row's training group, decided from the robot's training: what it
// says and which buttons it has. The same in Play and Lab. One main button,
// always first and always the same width, so it never moves: "Train" while
// the robot does not train (with or without a brain) and while it is paused
// (it carries on exactly where it was), "Pause" while it trains. After it, in
// this order and only when they apply: Stop, the robot's state, another robot
// that trains (named, a click going to it), an error. Nothing is said for
// "not training": the button says it. What the buttons do is
// `useTrainingControls` (TrainPanels.tsx); this only decides.
import type { RunStatus, SearchInfo } from "../../api/types";
import { roundText } from "./searchModel";

/** A dot beside a state: lit while it trains, hollow while paused. */
export type GroupLed = "live" | "paused";

export interface GroupState {
  /** The full state: "Training · brain 1542", "round 11 · body 4 of 6". */
  text: string;
  /** The same for a narrow bar: "brain 1542", "round 11", "Paused". */
  short: string;
  tip: string;
  led: GroupLed;
}

/** Another robot that trains (or is paused); a click goes to it. */
export interface GroupOther {
  robotId: string;
  text: string;
  short: string;
  tip: string;
  led: GroupLed;
}

export type GroupAction = "train" | "pause" | "resume" | "stop";

export interface GroupButton {
  action: GroupAction;
  label: string;
  tip: string;
  /** The orange filled look: Train (also when it carries on a paused training). Pause and Stop are quiet. */
  primary: boolean;
  disabled: boolean;
}

/** One element of the group, in the order it is shown. */
export type GroupPart =
  | { kind: "main"; button: GroupButton }
  | { kind: "stop"; button: GroupButton }
  | { kind: "state"; state: GroupState }
  | { kind: "other"; other: GroupOther }
  | { kind: "error"; text: string };

export interface TrainingGroup {
  /** The main button, the group's first element in every state: Train, or Pause while it trains. */
  main: GroupButton;
  /** Stop, while it trains or is paused. */
  stop: GroupButton | null;
  /** The robot's own training state; null while it does not train. */
  state: GroupState | null;
  other: GroupOther | null;
  error: string | null;
  /** All of the above that apply, in the order they are shown: main, Stop, state, other, error. */
  parts: GroupPart[];
}

/** Where a running body search is: training one of its living bodies (its place among them), or comparing them. */
export type SearchStep = { kind: "body"; at: number; of: number } | { kind: "comparing" } | null;

/** Another robot's training, from the lists. */
export interface OtherTraining {
  robotId: string;
  robotName: string;
  status: "running" | "paused";
  /** Its brain's generation (a brain that trains alone). */
  generation: number | null;
  /** Its body search, when that is what trains. */
  search: Pick<SearchInfo, "status" | "round" | "stop_at_round"> | null;
}

export interface GroupInput {
  /** The robot's training state (its search's when it has one). */
  status: RunStatus;
  /** Whether it has a brain (the button says "Train" either way; what it does differs, see the tips). */
  hasBrain: boolean;
  /** Its brain's generation (named "brain N"). */
  generation: number | null;
  search: Pick<SearchInfo, "status" | "round" | "stop_at_round"> | null;
  step: SearchStep;
  other: OtherTraining | null;
  ready: boolean;
  busy: boolean;
  /** Whether Train can start now (`useTrainingControls().canTrainMore`). */
  canTrain: boolean;
  /** Train asks the body search's settings first (the switch is on, no search yet). */
  asksSettings: boolean;
  tips: { train: string; pause: string; stop: string };
  /** "Stop after N more rounds" of the Body search panel: its number, or that it is not one. */
  rounds: RoundsLimit;
  error: string | null;
}

export interface RoundsLimit {
  value: number | null;
  bad: boolean;
}

/** The field "stop after N more rounds": empty is no limit; else a whole number, 1 or more. */
export function readRoundsLimit(text: string): RoundsLimit {
  const t = text.trim();
  if (t === "") return { value: null, bad: false };
  const n = Number(t);
  return Number.isInteger(n) && n >= 1 ? { value: n, bad: false } : { value: null, bad: true };
}

const OFFLINE = "Training needs the Tobor server";

/** "round 11", "round 11 of 20" (with the search's limit). */
function roundWords(s: Pick<SearchInfo, "status" | "round" | "stop_at_round">): string {
  return `${roundText(s)}${s.stop_at_round !== null && s.stop_at_round !== undefined ? ` of ${s.stop_at_round}` : ""}`;
}

function ownState(p: GroupInput): GroupState | null {
  if (p.status === "stopped") return null;
  const paused = p.status === "paused";
  const led: GroupLed = paused ? "paused" : "live";
  if (p.search) {
    const round = roundWords(p.search);
    const where = p.step?.kind === "body" ? `body ${p.step.at} of ${p.step.of}` : p.step?.kind === "comparing" ? "comparing" : null;
    const at = where ? `${round} · ${where}` : round;
    return {
      text: paused ? `Paused · ${round}` : at,
      short: paused ? "Paused" : roundText(p.search),
      tip: paused
        ? `Evolution is paused at ${round}. Train carries on exactly where it was.`
        : `Evolution is at ${at}${p.step?.kind === "comparing" ? " of its bodies" : ""}. It runs on the server, also with this page closed.`,
      led,
    };
  }
  const brain = p.generation !== null ? `brain ${p.generation}` : null;
  return {
    text: `${paused ? "Paused" : "Training"}${brain ? ` · ${brain}` : ""}`,
    short: paused ? "Paused" : (brain ?? "Training"),
    tip: paused
      ? `Training is paused${brain ? ` at ${brain}` : ""}. Train carries on where it left off.`
      : `Training${brain ? `, at ${brain}` : ""}. It runs on the server, also with this page closed.`,
    led,
  };
}

function otherState(o: OtherTraining): GroupOther {
  const paused = o.status === "paused";
  const led: GroupLed = paused ? "paused" : "live";
  if (o.search) {
    const round = roundWords(o.search);
    return {
      robotId: o.robotId,
      text: `${o.robotName} · ${paused ? "paused, " : ""}${round}`,
      short: o.robotName,
      tip: `${o.robotName}'s evolution ${paused ? "is paused at" : "is at"} ${round}. Click to watch it.`,
      led,
    };
  }
  const brain = o.generation !== null ? `brain ${o.generation}` : null;
  return {
    robotId: o.robotId,
    text: `${o.robotName} · ${paused ? "paused" : "training"}${brain ? `, ${brain}` : ""}`,
    short: o.robotName,
    tip: `${o.robotName} ${paused ? "is paused" : "is training"}${brain ? ` at ${brain}` : ""}. Click to watch it.`,
    led,
  };
}

function trainButton(p: GroupInput): GroupButton {
  const label = p.busy ? (p.other ? "Stopping…" : "Starting…") : "Train";
  // The rounds limit applies to a search that is resumed, not to one that is still to be set up.
  const limited = p.search !== null && !p.asksSettings;
  if (!p.ready) return { action: "train", label, tip: OFFLINE, primary: true, disabled: true };
  if (limited && p.rounds.bad) {
    return { action: "train", label, tip: "“Stop after” in the Evolution panel is not a whole number of rounds: correct it or leave it empty.", primary: true, disabled: true };
  }
  const n = limited ? p.rounds.value : null;
  const tip = n !== null ? `${p.tips.train}. Stops by itself after ${n} more round${n === 1 ? "" : "s"} (set in the Evolution panel).` : p.tips.train;
  return { action: "train", label, tip, primary: true, disabled: !p.canTrain };
}

/** The training group of the top row, from the robot's training and what else trains. */
export function trainingGroup(p: GroupInput): TrainingGroup {
  const off = !p.ready;
  const pause: GroupButton = { action: "pause", label: "Pause", tip: off ? OFFLINE : p.tips.pause, primary: false, disabled: off };
  const stop: GroupButton = { action: "stop", label: "Stop", tip: off ? OFFLINE : p.tips.stop, primary: false, disabled: off };
  // Paused, the main button is Train again: it carries on exactly where it was.
  const resume: GroupButton = {
    action: "resume",
    label: "Train",
    tip: off ? OFFLINE : p.search ? "Carry on with the evolution exactly where it was" : "Carry on training where it left off",
    primary: true,
    disabled: off,
  };
  const main = p.status === "running" ? pause : p.status === "paused" ? resume : trainButton(p);
  const g = {
    main,
    stop: p.status === "stopped" ? null : stop,
    state: ownState(p),
    other: p.other ? otherState(p.other) : null,
    error: p.error,
  };
  const parts: GroupPart[] = [{ kind: "main", button: g.main }];
  if (g.stop) parts.push({ kind: "stop", button: g.stop });
  if (g.state) parts.push({ kind: "state", state: g.state });
  if (g.other) parts.push({ kind: "other", other: g.other });
  if (g.error) parts.push({ kind: "error", text: g.error });
  return { ...g, parts };
}
