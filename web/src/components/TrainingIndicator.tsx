// The app-wide answer to "is anything training right now?": shown in the top
// bar while a brain trains (or is paused), or while a body search runs (or is
// paused), absent otherwise. Clicking it opens that robot. While that robot is
// the one on screen it is absent too: the screen itself says so, once.
import { useApp } from "../state/appStore";
import { leaveEditor } from "../state/editor";
import { resolveRobotId, setRobot, useSelections } from "../state/selections";
import { activeRun, useTrain } from "../workspaces/train/trainStore";
import { useSearch } from "../workspaces/train/searchStore";
import { activeSearch, bodyNameLower } from "../workspaces/train/searchModel";
import { Tip } from "./Tip";
import { useSteadyTraining } from "../workspaces/train/SearchPanels";

/** Leave an open editor (asking about unsaved changes), then choose the robot. */
async function openOn(robotId: string): Promise<void> {
  if (!(await leaveEditor())) return;
  if (useApp.getState().robots.some((r) => r.id === robotId)) setRobot(robotId);
}

export function TrainingIndicator() {
  const runs = useTrain((s) => s.runs);
  const searches = useSearch((s) => s.searches);
  const editing = useApp((s) => s.editor) !== null;
  const library = useApp((s) => s.robots);
  const picked = useSelections((s) => s.robotId);
  const shownRobot = editing ? null : resolveRobotId(picked, library);
  const search = activeSearch(searches);
  const a = activeRun(runs);
  const training = useSteadyTraining(search);
  // The body in training is an ordinary run with `search` set; its generation counts up live.
  const bodyGen = useTrain((s) => (search ? (s.runs.find((r) => r.search?.search === search.id && r.search.body === training)?.generation ?? null) : null));
  if (search) {
    if (shownRobot === search.robot_id) return null;
    const paused = search.status === "paused";
    const round = search.round + 1;
    const now = training !== null ? `${bodyNameLower(training)}${bodyGen !== null ? `, generation ${bodyGen}` : ""}` : "comparing the bodies";
    const limit = search.stop_at_round !== null ? ` of ${search.stop_at_round}` : "";
    return (
      <Tip text={`${paused ? "Paused" : "Searching for a better body for"} ${search.robot_name} · round ${round}${limit} · ${now}. The search runs in the background on the server. Click to watch it.`}>
        <button className={`training-ind${paused ? " paused" : ""}`} onClick={() => void openOn(search.robot_id)}>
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
  if (!a || shownRobot === a.robot_id) return null;
  const paused = a.status === "paused";
  return (
    <Tip text={`${paused ? "Paused" : "Training"} ${a.robot_name} · generation ${a.generation}. Training runs in the background on the server. Click to watch it.`}>
      <button className={`training-ind${paused ? " paused" : ""}`} onClick={() => void openOn(a.robot_id)}>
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
