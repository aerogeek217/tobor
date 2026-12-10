// The single app-wide answer to "is anything training right now?": shown in
// the top bar on every tab while a brain trains (or is paused), or while a
// body search runs (or is paused), absent otherwise. Clicking it opens Train
// on that robot and brain, or on that search.
import { useApp } from "../state/appStore";
import { useRobotEditor } from "../state/robotStore";
import { openRobot } from "../state/library";
import { activeRun, useTrain } from "../workspaces/train/trainStore";
import { useSearch } from "../workspaces/train/searchStore";
import { activeSearch, bodyNameLower } from "../workspaces/train/searchModel";
import { getSearchSync, getTrainSync } from "../workspaces/train/sync";
import { Tip } from "./Tip";
import { useSteadyTraining } from "../workspaces/train/SearchPanels";

async function openOn(robotId: string): Promise<boolean> {
  const inLibrary = useApp.getState().robots.some((r) => r.id === robotId);
  if (inLibrary && useRobotEditor.getState().history.present.id !== robotId) {
    if (!(await openRobot(robotId, { stay: true }))) return false;
  }
  return true;
}

export function TrainingIndicator() {
  const runs = useTrain((s) => s.runs);
  const searches = useSearch((s) => s.searches);
  const search = activeSearch(searches);
  const a = activeRun(runs);
  const training = useSteadyTraining(search);
  // The body in training is an ordinary run with `search` set; its generation counts up live.
  const bodyGen = useTrain((s) => (search ? (s.runs.find((r) => r.search?.search === search.id && r.search.body === training)?.generation ?? null) : null));
  if (search) {
    const paused = search.status === "paused";
    const round = search.round + 1;
    const now = training !== null ? `${bodyNameLower(training)}${bodyGen !== null ? `, generation ${bodyGen}` : ""}` : "comparing the bodies";
    const limit = search.stop_at_round !== null ? ` of ${search.stop_at_round}` : "";
    const open = async () => {
      if (!(await openOn(search.robot_id))) return;
      getSearchSync().select(search.id);
      useApp.getState().setWorkspace("train");
    };
    return (
      <Tip text={`${paused ? "Paused" : "Searching for a better body for"} ${search.robot_name} · round ${round}${limit} · ${now}. The search runs in the background on the server, whichever tab you are on. Click to watch it.`}>
        <button className={`training-ind${paused ? " paused" : ""}`} onClick={() => void open()}>
          {paused ? <span className="led-off" /> : <span className="live-dot" />}
          <span className="wide-only">
            {paused ? "Paused" : "Body search"} {search.robot_name} · round {round}{limit} · {now}
          </span>
          <span className="narrow-only">
            {paused ? "Paused" : "Search"} · round {round}
          </span>
        </button>
      </Tip>
    );
  }
  if (!a) return null;
  const paused = a.status === "paused";
  const open = async () => {
    if (!(await openOn(a.robot_id))) return;
    getSearchSync().select(null);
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
