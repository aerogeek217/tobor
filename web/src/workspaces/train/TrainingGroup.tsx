// The top row's training group, after the robot and its pencil, the same in
// Play and Lab: Train / Train more, or the state with Pause (Resume) and
// Stop; another robot that trains, named, a click going to it; an error from
// a button. What it shows is decided in trainingGroupModel.ts, what the buttons do
// in `useTrainingControls`.
import type { ReactNode } from "react";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { useApp } from "../../state/appStore";
import { setRobot } from "../../state/selections";
import { PauseGlyph, useTrainingControls } from "./TrainPanels";
import { useSearch } from "./searchStore";
import { useSteadyTraining } from "./SearchPanels";
import { inSearch } from "./searchModel";
import { useRoundsFor } from "./roundsLimit";
import { trainingGroup, type GroupAction, type GroupLed, type OtherTraining, type SearchStep } from "./trainingGroupModel";

const ICONS: Record<GroupAction, ReactNode> = { train: Icon.play, resume: Icon.play, pause: <PauseGlyph />, stop: Icon.stop };

function Led({ led }: { led: GroupLed }) {
  return led === "live" ? <span className="live-dot" /> : <span className="led-off" />;
}

export function TrainingGroup({ robotId }: { robotId: string }) {
  const c = useTrainingControls(robotId);
  const library = useApp((s) => s.robots);
  const training = useSteadyTraining(c.search);
  const detail = useSearch((x) => (c.search && x.detail?.info.id === c.search.id ? x.detail : null));
  const { limit } = useRoundsFor(c.search?.id ?? null);

  // Which living body trains, by its place among them (as the steps of a round count it).
  let step: SearchStep = null;
  if (c.search && c.search.status !== "stopped") {
    if (training === null) step = { kind: "comparing" };
    else if (detail) {
      const living = inSearch(detail.summary.variants)
        .filter((v) => v.retired === null)
        .map((v) => v.id);
      const at = living.indexOf(training) + 1;
      if (at > 0) step = { kind: "body", at, of: living.length };
    }
  }
  const other: OtherTraining | null = c.otherSearch
    ? { robotId: c.otherSearch.robot_id, robotName: c.otherSearch.robot_name, status: c.otherSearch.status === "paused" ? "paused" : "running", generation: null, search: c.otherSearch }
    : c.otherRun
      ? { robotId: c.otherRun.robot_id, robotName: c.otherRun.robot_name, status: c.otherRun.status === "paused" ? "paused" : "running", generation: c.otherRun.generation, search: null }
      : null;

  const g = trainingGroup({
    status: c.status,
    hasBrain: c.brain !== null,
    generation: c.brain?.generation ?? null,
    search: c.search,
    step,
    other,
    ready: c.ready,
    busy: c.busy,
    canTrain: c.canTrainMore,
    asksSettings: c.asksSettings,
    tips: { train: c.trainMoreTip, pause: c.pauseTip, stop: c.stopTip },
    rounds: limit,
    error: c.err,
  });

  const act = (a: GroupAction) => {
    if (a === "train") void c.trainMore(limit.value);
    else if (a === "pause") c.pause();
    else if (a === "resume") c.unpause();
    else c.stop();
  };

  return (
    <div className="train-group" role="group" aria-label="Training">
      {g.other && (
        <Tip text={g.other.tip}>
          <button
            type="button"
            className={`tg-other ${g.other.led}`}
            aria-label={g.other.text}
            onClick={() => {
              if (library.some((r) => r.id === g.other!.robotId)) setRobot(g.other!.robotId);
            }}
          >
            <Led led={g.other.led} />
            <span className="wide-only">{g.other.text}</span>
            <span className="narrow-only tg-name">{g.other.short}</span>
          </button>
        </Tip>
      )}
      {g.state && (
        <Tip text={g.state.tip}>
          <span className={`tg-state ${g.state.led}`} tabIndex={0}>
            <Led led={g.state.led} />
            <span className="wide-only">{g.state.text}</span>
            <span className="narrow-only">{g.state.short}</span>
          </span>
        </Tip>
      )}
      {g.buttons.map((b) => (
        <Tip key={b.action} text={b.tip}>
          <button type="button" className={`pill small tg-btn ${b.primary ? "primary" : "quiet"}${b.action === "train" ? "" : " tg-icon"}`} aria-label={b.label} disabled={b.disabled} onClick={() => act(b.action)}>
            {ICONS[b.action]}
            <span className="tg-label">{b.label}</span>
          </button>
        </Tip>
      ))}
      {g.error && (
        <Tip text={`${g.error} Click to dismiss.`}>
          <button type="button" className="tg-err" role="alert" aria-label={g.error} onClick={c.clearErr}>
            !<span className="tg-err-text">{g.error}</span>
          </button>
        </Tip>
      )}
    </div>
  );
}
