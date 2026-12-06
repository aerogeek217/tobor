import { useEffect } from "react";
import { selectServerReady, useApp, type Workspace } from "./state/appStore";
import { useRobotEditor } from "./state/robotStore";
import { useCourseEditor } from "./state/courseStore";
import { isDirty } from "./state/docStore";
import { initialRobot, saveCourse, saveRobot } from "./state/library";
import { LibraryPanel } from "./components/LibraryPanel";
import { Icon, Mark } from "./components/icons";
import { isTyping } from "./components/WorldCanvas";
import { BuildWorkspace } from "./workspaces/build/BuildWorkspace";
import { CourseWorkspace } from "./workspaces/course/CourseWorkspace";
import { TrainWorkspace } from "./workspaces/train/TrainWorkspace";
import { TrainThisRobotButton, WatchHereButton } from "./workspaces/train/links";
import { ws } from "./state/appStore";

const WORKSPACES: Array<{ id: Workspace; label: string; key: string }> = [
  { id: "build", label: "Build", key: "1" },
  { id: "course", label: "Course", key: "2" },
  { id: "train", label: "Train", key: "3" },
];

function ConnectionBadge() {
  const kind = useApp((s) => s.backendKind);
  const ready = useApp(selectServerReady);
  const hello = useApp((s) => s.hello);
  const wsStatus = useApp((s) => s.wsStatus);
  const mismatch = useApp((s) => s.versionMismatch);
  const reprobe = useApp((s) => s.reprobe);
  if (kind === "probing") {
    return (
      <span className="conn probing">
        <span className="led" />
        connecting…
      </span>
    );
  }
  if (kind === "local") {
    return (
      <span
        className="conn local"
        title="The Tobor server is not reachable. The library is stored in this browser (localStorage). Test drive, course generation and training need the server: run `cargo run --release -p tobor-server`."
      >
        <span className="led" />
        local mode · browser storage
        <button
          onClick={() => {
            ws.retryNow();
            void reprobe();
          }}
        >
          retry
        </button>
      </span>
    );
  }
  return (
    <span className={`conn ${ready ? "server" : "local"}`} title={mismatch ?? (ready ? "Library, playground and training on the Tobor server." : `REST is up; live socket is ${wsStatus}.`)}>
      <span className="led" />
      {mismatch ? "protocol mismatch" : ready ? `server · ${hello?.threads ?? "?"} threads` : `server · socket ${wsStatus}`}
    </span>
  );
}

function DocName() {
  const ws = useApp((s) => s.workspace);
  const robotName = useRobotEditor((s) => s.history.present.name);
  const robotDirty = useRobotEditor(isDirty);
  const courseName = useCourseEditor((s) => s.history.present.name);
  const courseDirty = useCourseEditor(isDirty);
  if (ws === "train") return null;
  const [name, dirty, save] = ws === "build" ? [robotName, robotDirty, saveRobot] : [courseName, courseDirty, saveCourse];
  return (
    <div className="docname">
      <span className="label">{ws === "build" ? "robot" : "course"}</span>
      <b>{name || "Untitled"}</b>
      {dirty && <span className="dirty-dot" title="Unsaved changes" />}
      <button className={`btn small ${dirty ? "primary" : "ghost"}`} onClick={() => void save()} title="Save (Ctrl+S)">
        {Icon.save} Save
      </button>
      {ws === "build" ? <TrainThisRobotButton /> : <WatchHereButton />}
    </div>
  );
}

function Toasts() {
  const toasts = useApp((s) => s.toasts);
  const dismiss = useApp((s) => s.dismissToast);
  return (
    <div className="toasts">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`} onClick={() => dismiss(t.id)}>
          {t.text}
        </div>
      ))}
    </div>
  );
}

export function App() {
  const workspace = useApp((s) => s.workspace);
  const setWorkspace = useApp((s) => s.setWorkspace);

  useEffect(() => {
    void useApp
      .getState()
      .init()
      .then(() => {
        // Open starter documents so neither editor starts blank.
        const { robots, courses } = useApp.getState();
        const r = useRobotEditor.getState();
        if (r.savedJson === null && r.history.past.length === 0) {
          const first = initialRobot(robots);
          if (first) r.load(first, true);
        }
        const c = useCourseEditor.getState();
        if (c.savedJson === null && c.history.past.length === 0) {
          const first = courses.find((x) => x.id === "rolling-hills") ?? courses[0];
          if (first) c.load(first, true);
        }
      });
    const warn = (e: BeforeUnloadEvent) => {
      if (isDirty(useRobotEditor.getState()) || isDirty(useCourseEditor.getState())) e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey && ["1", "2", "3"].includes(e.key)) {
        setWorkspace(WORKSPACES[Number(e.key) - 1].id);
        e.preventDefault();
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (isTyping()) (document.activeElement as HTMLElement).blur();
        const w = useApp.getState().workspace;
        if (w === "build") void saveRobot();
        else if (w === "course") void saveCourse();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setWorkspace]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="wordmark">
          <Mark />
          <span>
            TOB<em>O</em>R
          </span>
        </div>
        <nav className="tabs">
          {WORKSPACES.map((w) => (
            <button key={w.id} className={`tab${workspace === w.id ? " on" : ""}`} onClick={() => setWorkspace(w.id)} title={`Alt+${w.key}`}>
              {w.label}
              <kbd>{w.key}</kbd>
            </button>
          ))}
        </nav>
        <DocName />
        <div className="spacer" />
        <ConnectionBadge />
      </header>
      <div className="body">
        <LibraryPanel />
        {workspace === "build" && <BuildWorkspace />}
        {workspace === "course" && <CourseWorkspace />}
        {workspace === "train" && <TrainWorkspace />}
      </div>
      <Toasts />
    </div>
  );
}
