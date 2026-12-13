// The top row's training section, after the robot and its pencil, the same in
// Play and Lab: one outlined group whose controls are always there, in the
// same places: Train (Pause while it trains), Stop, the Body search switch
// (`bodySearch`, kept by TrainWorkspace.tsx), Settings, Reset brain and
// Family tree; then the state, another robot that trains (named, a click
// going to it) and an error, each when it applies. What it shows is decided
// in trainingGroupModel.ts, what the buttons do in `useTrainingControls` and
// `useResetBrain`.
import type { ReactNode } from "react";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { useApp } from "../../state/appStore";
import { setRobot } from "../../state/selections";
import { setView, usePanels } from "../../state/view";
import { PauseGlyph, useResetBrain, useTrainingControls } from "./TrainPanels";
import { useSearch } from "./searchStore";
import { useSteadyTraining } from "./SearchPanels";
import { inSearch } from "./searchModel";
import { useRoundsFor } from "./roundsLimit";
import { trainingGroup, type GroupAction, type GroupButton, type GroupLed, type OtherTraining, type SearchStep } from "./trainingGroupModel";

const ICONS: Record<GroupAction, ReactNode> = {
  train: Icon.play,
  resume: Icon.play,
  pause: <PauseGlyph />,
  stop: Icon.stop,
  settings: Icon.gear,
  reset: Icon.reset,
  tree: Icon.tree,
};

function Led({ led }: { led: GroupLed }) {
  return led === "live" ? <span className="live-dot" /> : led === "paused" ? <span className="led-off" /> : <span className="spinner" />;
}

/** Lab's Evolution panel: Lab, the panel opened, scrolled into view and given the keyboard focus once it is drawn. */
function showFamilyTree() {
  setView("lab");
  usePanels.getState().setOpen("search.view", true);
  let tries = 0;
  const reach = () => {
    const el = document.querySelector<HTMLElement>("section.search-panel");
    if (!el) {
      // Lab draws it on the next frames (the evolution may still be loading).
      if (++tries < 60) requestAnimationFrame(reach);
      return;
    }
    el.scrollIntoView({ block: "start", behavior: "smooth" });
    if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "-1");
    el.focus({ preventScroll: true });
  };
  requestAnimationFrame(reach);
}

export function TrainingGroup({ robotId, bodySearch }: { robotId: string; bodySearch: ReactNode }) {
  const c = useTrainingControls(robotId);
  const r = useResetBrain(robotId);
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
    waiting: c.waiting,
    resetOffered: r.offered,
    resetBusy: r.busy,
    canTrain: c.canTrainMore,
    asksSettings: c.asksSettings,
    tips: { train: c.trainMoreTip, pause: c.pauseTip, stop: c.stopTip },
    rounds: limit,
    error: c.err,
  });

  // Called in the click itself: a Train, Pause or Stop marks the robot as waiting before anything is sent.
  const act = (a: GroupAction) => {
    if (a === "train") void c.trainMore(limit.value);
    else if (a === "pause") c.pause();
    else if (a === "resume") c.unpause();
    else if (a === "stop") c.stop();
    else if (a === "settings") c.openSettings();
    else if (a === "reset") void r.reset();
    else showFamilyTree();
  };

  // Keyed by its place, not its action: the main button stays the same element from Train to Pause and back.
  // `tg-icon` buttons lose their label at the second breakpoint, `tg-tool` ones at the first (look.css).
  const button = (key: string, b: GroupButton, cls: string) => (
    <Tip key={key} text={b.tip}>
      <button type="button" className={`pill small tg-btn ${b.primary ? "primary" : "quiet"} ${cls}`} aria-label={b.label} aria-busy={b.spinner || undefined} disabled={b.disabled} onClick={() => act(b.action)}>
        {b.spinner ? <span className="spinner" aria-hidden="true" /> : ICONS[b.action]}
        <span className="tg-label">{b.label}</span>
      </button>
    </Tip>
  );

  return (
    <div className="train-group" role="group" aria-label="Training">
      {g.parts.map((part) => {
        switch (part.kind) {
          case "main":
            return button("main", part.button, "tg-main tg-icon");
          case "stop":
            return button("stop", part.button, "tg-icon");
          case "bodySearch":
            return <span key="bodySearch" className="tg-switch">{bodySearch}</span>;
          case "settings":
          case "reset":
          case "tree":
            return button(part.kind, part.button, "tg-tool");
          case "state":
            return (
              <Tip key="state" text={part.state.tip}>
                <span className={`tg-state ${part.state.led}`} tabIndex={0} role="status">
                  <Led led={part.state.led} />
                  <span className="tg-state-text wide-only">{part.state.text}</span>
                  <span className="tg-state-text narrow-only">{part.state.short}</span>
                </span>
              </Tip>
            );
          case "other": {
            const o = part.other;
            return (
              <Tip key="other" text={o.tip}>
                <button
                  type="button"
                  className={`tg-other ${o.led}`}
                  aria-label={o.text}
                  onClick={() => {
                    if (library.some((x) => x.id === o.robotId)) setRobot(o.robotId);
                  }}
                >
                  <Led led={o.led} />
                  <span className="wide-only">{o.text}</span>
                  <span className="narrow-only tg-name">{o.short}</span>
                </button>
              </Tip>
            );
          }
          case "error":
            return (
              <Tip key="error" text={`${part.text} Click to dismiss.`}>
                <button type="button" className="tg-err" role="alert" aria-label={part.text} onClick={c.clearErr}>
                  !<span className="tg-err-text">{part.text}</span>
                </button>
              </Tip>
            );
        }
      })}
    </div>
  );
}
