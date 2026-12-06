// The single app-wide answer to "is anything training right now?": shown in
// the top bar on every tab while a brain trains (or is paused), absent
// otherwise. Clicking it opens Train on that robot and brain.
import { useApp } from "../state/appStore";
import { useRobotEditor } from "../state/robotStore";
import { openRobot } from "../state/library";
import { activeRun, useTrain } from "../workspaces/train/trainStore";
import { getTrainSync } from "../workspaces/train/sync";
import { Tip } from "./Tip";

export function TrainingIndicator() {
  const runs = useTrain((s) => s.runs);
  const a = activeRun(runs);
  if (!a) return null;
  const paused = a.status === "paused";
  const open = async () => {
    const inLibrary = useApp.getState().robots.some((r) => r.id === a.robot_id);
    if (inLibrary && useRobotEditor.getState().history.present.id !== a.robot_id) {
      if (!(await openRobot(a.robot_id, { stay: true }))) return;
    }
    getTrainSync().select(a.id);
    useApp.getState().setWorkspace("train");
  };
  return (
    <Tip text={`${paused ? "Paused" : "Training"} ${a.robot_name} · generation ${a.generation}. Training runs in the background on the server, whichever tab you are on. Click to watch it.`}>
      <button className={`training-ind${paused ? " paused" : ""}`} onClick={() => void open()}>
        {paused ? <span className="led-off" /> : <span className="live-dot" />}
        <span className="wide-only">
          {paused ? "Paused" : "Training"} {a.robot_name} · generation {a.generation}
        </span>
        <span className="narrow-only">
          {paused ? "Paused" : "Training"} · gen {a.generation}
        </span>
      </button>
    </Tip>
  );
}
