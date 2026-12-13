// The top row's training section, decided from the robot's training: what it
// says and which controls it has. The same in Play and Lab. Every control is
// always there, in one fixed order, and never moves; one that cannot act is
// disabled, its tooltip saying why: the main button (always the same width:
// "Train" while the robot does not train, with or without a brain, and while
// it is paused, since it carries on exactly where it was; "Pause" while it
// trains), Stop, the Body search switch, Settings, Reset brain and Family
// tree. After them, only when they apply, as they are not controls: the
// robot's state, another robot that trains (named, a click going to it), an
// error. Nothing is said for "not training": the button says it.
//
// A click on Train, Pause or Stop makes the robot wait for the server's answer
// (`Wait`, kept per robot in trainingWait.ts): the clicked button spins, Train
// and Stop are held, the state reads "Starting…", "Pausing…" or "Stopping…".
// `waitEnd` says when that is over. What the controls do is
// `useTrainingControls` (TrainPanels.tsx); this only decides.
import type { RunStatus, SearchInfo } from "../../api/types";
import { roundText } from "./searchModel";

/** A dot beside a state: lit while it trains, hollow while paused, a spinner while it waits for the server. */
export type GroupLed = "live" | "paused" | "wait";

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

export type GroupAction = "train" | "pause" | "resume" | "stop" | "settings" | "reset" | "tree";

export interface GroupButton {
  action: GroupAction;
  label: string;
  tip: string;
  /** The orange filled look: Train (also when it carries on a paused training). The others are quiet. */
  primary: boolean;
  disabled: boolean;
  /** A spinner in place of its icon: the button that was clicked, while the robot waits for the server. */
  spinner: boolean;
}

/** What a click on Train, Pause or Stop waits for: the training to start (or carry on), to pause, to stop. */
export type WaitKind = "start" | "pause" | "stop";

/** One element of the section, in the order it is shown. */
export type GroupPart =
  | { kind: "main"; button: GroupButton }
  | { kind: "stop"; button: GroupButton }
  | { kind: "bodySearch" }
  | { kind: "settings"; button: GroupButton }
  | { kind: "reset"; button: GroupButton }
  | { kind: "tree"; button: GroupButton }
  | { kind: "state"; state: GroupState }
  | { kind: "other"; other: GroupOther }
  | { kind: "error"; text: string };

/** The controls, always shown, in this order. */
export const CONTROLS = ["main", "stop", "bodySearch", "settings", "reset", "tree"] as const;

export interface TrainingGroup {
  /** The main button, the section's first element in every state: Train, or Pause while it trains. */
  main: GroupButton;
  /** Stop, always there; disabled while the robot does not train. */
  stop: GroupButton;
  /** Settings: of the robot's training, or for a robot with neither brain nor search the dialog Train opens. */
  settings: GroupButton;
  /** Which dialog Settings opens: the change of the training's settings, or the new training's. */
  settingsOpens: "change" | "new";
  reset: GroupButton;
  /** Family tree: Lab's Evolution panel. */
  tree: GroupButton;
  /** The robot's own training state, or what it waits for; null while it does not train and waits for nothing. */
  state: GroupState | null;
  other: GroupOther | null;
  error: string | null;
  /** The controls, then the state, another robot and an error when they apply, in the order they are shown. */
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
  /** What a click on Train, Pause or Stop waits for; null when nothing. */
  waiting: WaitKind | null;
  /** Whether Reset brain is offered now (`resetOffered`: there is a brain and nothing trains). */
  resetOffered: boolean;
  /** A reset under way. */
  resetBusy: boolean;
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
  const b = { action: "train" as const, label: "Train", primary: true, spinner: false };
  // The rounds limit applies to a search that is resumed, not to one that is still to be set up.
  const limited = p.search !== null && !p.asksSettings;
  if (!p.ready) return { ...b, tip: OFFLINE, disabled: true };
  if (limited && p.rounds.bad) {
    return { ...b, tip: "“Stop after” in the Evolution panel is not a whole number of rounds: correct it or leave it empty.", disabled: true };
  }
  const n = limited ? p.rounds.value : null;
  const tip = n !== null ? `${p.tips.train}. Stops by itself after ${n} more round${n === 1 ? "" : "s"} (set in the Evolution panel).` : p.tips.train;
  return { ...b, tip, disabled: !p.canTrain };
}

/** What the state reads while the robot waits for the server. */
export const WAIT_WORDS: Record<WaitKind, string> = { start: "Starting…", pause: "Pausing…", stop: "Stopping…" };
const WAIT_TIP = "Waiting for the server";

function waitState(kind: WaitKind): GroupState {
  return { text: WAIT_WORDS[kind], short: WAIT_WORDS[kind], tip: WAIT_TIP, led: "wait" };
}

/** Holds a button while the robot waits, the clicked one spinning; its label and place stay. */
function held(b: GroupButton, spinner: boolean): GroupButton {
  return { ...b, disabled: true, spinner, tip: spinner ? WAIT_TIP : b.tip };
}

/** The training section of the top row, from the robot's training and what else trains. */
export function trainingGroup(p: GroupInput): TrainingGroup {
  const off = !p.ready;
  const quiet = { primary: false, spinner: false };
  const pause: GroupButton = { ...quiet, action: "pause", label: "Pause", tip: off ? OFFLINE : p.tips.pause, disabled: off };
  const stopped = p.status === "stopped";
  const stop: GroupButton = { ...quiet, action: "stop", label: "Stop", tip: off ? OFFLINE : stopped ? "Not training" : p.tips.stop, disabled: off || stopped };
  // Paused, the main button is Train again: it carries on exactly where it was.
  const resume: GroupButton = {
    action: "resume",
    label: "Train",
    tip: off ? OFFLINE : p.search ? "Carry on with the evolution exactly where it was" : "Carry on training where it left off",
    primary: true,
    disabled: off,
    spinner: false,
  };
  let main = p.status === "running" ? pause : p.status === "paused" ? resume : trainButton(p);
  let stopButton = stop;
  if (p.waiting) {
    main = held(main, p.waiting !== "stop");
    stopButton = held(stop, p.waiting === "stop");
  }

  const fresh = !p.hasBrain && p.search === null;
  const settings: GroupButton = { ...quiet, action: "settings", label: "Settings", tip: off ? OFFLINE : fresh ? "Settings for the first training" : "Changes apply from here on", disabled: off };
  const resetWhy = !p.hasBrain ? "No brain yet" : !p.resetOffered || p.waiting ? "Stop training first" : off ? OFFLINE : null;
  const reset: GroupButton = {
    ...quiet,
    action: "reset",
    label: "Reset brain",
    tip: resetWhy ?? (p.search ? "Deletes the brain and its body search" : "Deletes the brain"),
    disabled: resetWhy !== null || p.resetBusy,
    spinner: p.resetBusy,
  };
  const tree: GroupButton = { ...quiet, action: "tree", label: "Family tree", tip: p.search ? "Opens the Evolution panel in Lab" : "No body search yet", disabled: p.search === null };

  const g = {
    main,
    stop: stopButton,
    settings,
    settingsOpens: fresh ? ("new" as const) : ("change" as const),
    reset,
    tree,
    state: p.waiting ? waitState(p.waiting) : ownState(p),
    other: p.other ? otherState(p.other) : null,
    error: p.error,
  };
  const parts: GroupPart[] = [
    { kind: "main", button: g.main },
    { kind: "stop", button: g.stop },
    { kind: "bodySearch" },
    { kind: "settings", button: g.settings },
    { kind: "reset", button: g.reset },
    { kind: "tree", button: g.tree },
  ];
  if (g.state) parts.push({ kind: "state", state: g.state });
  if (g.other) parts.push({ kind: "other", other: g.other });
  if (g.error) parts.push({ kind: "error", text: g.error });
  return { ...g, parts };
}

// ---------------------------------------------------------------- waiting for the server

/** A wait gives up after this long without an answer, ms. */
export const WAIT_LIMIT_MS = 30_000;
export const NO_ANSWER = "No answer from the server.";

/** What a click on Train, Pause or Stop waits for, from when, and the robot's training as it was then. */
export interface Wait {
  kind: WaitKind;
  /** `trainingKey` at the click. */
  from: string;
  /** When it began, ms. */
  since: number;
}

/** The robot's training now, as far as a wait is concerned. */
export interface TrainingNow {
  status: RunStatus;
  key: string;
}

/** The robot's training in one word: which brain, which search, in which state. A change of any of them answers a wait. */
export function trainingKey(t: { brain: { id: string } | null; search: { id: string } | null; status: RunStatus }): string {
  return `${t.search?.id ?? ""}|${t.brain?.id ?? ""}|${t.status}`;
}

/** Which wait a click on a main or Stop button begins. */
export function waitFor(action: "train" | "resume" | "pause" | "stop"): WaitKind {
  return action === "pause" ? "pause" : action === "stop" ? "stop" : "start";
}

/**
 * Whether a wait is over: "answered" once the robot's training changed from
 * what it was at the click (a start, only once something runs: starting from
 * a brain of its own that trains, the brain stops before the search starts),
 * "timeout" after `WAIT_LIMIT_MS` without that, else null. An error from the
 * server, or a command that could not be sent, ends it too (trainingWait.ts).
 */
export function waitEnd(w: Wait, now: TrainingNow, at: number): "answered" | "timeout" | null {
  if (now.key !== w.from && (w.kind !== "start" || now.status === "running")) return "answered";
  return at - w.since >= WAIT_LIMIT_MS ? "timeout" : null;
}
