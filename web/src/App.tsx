import { useEffect } from "react";
import { useApp, type Workspace } from "./state/appStore";
import { editorHasChanges, leaveEditor, saveEditor } from "./state/editor";
import { reconcileWithLibrary } from "./state/selections";
import { useView, type View } from "./state/view";
import { Tip } from "./components/Tip";
import { TrainingIndicator } from "./components/TrainingIndicator";
import { ConnectionBadge } from "./components/ConnectionBadge";
import { LeaveDialog } from "./components/LeaveDialog";
import { isTyping } from "./components/WorldCanvas";
import { TrainWorkspace } from "./workspaces/train/TrainWorkspace";
import { RaceWorkspace } from "./workspaces/run/RunWorkspace";
import { EditorScreen } from "./workspaces/editor/EditorScreen";
import { HowItWorks, useHowItWorks } from "./components/HowItWorks";
import { startTrainingSync } from "./workspaces/train/sync";
import { startTrainSelectionSync } from "./workspaces/train/trainSelection";

/** The two tabs, in order (keys 1 and 2). */
export const WORKSPACES: Array<{ id: Workspace; label: string; key: string; desc: string }> = [
  { id: "train", label: "Train", key: "1", desc: "Let a robot practise until its brain works" },
  { id: "race", label: "Race", key: "2", desc: "Send a trained robot down any course" },
];

/** Play | Lab, for both tabs: watching and deciding, or every number. */
function ViewSwitch() {
  const view = useView((s) => s.view);
  const setView = useView((s) => s.setView);
  const opts: Array<{ id: View; label: string; tip: string }> = [
    { id: "play", label: "Play", tip: "Watch and decide what to do next" },
    { id: "lab", label: "Lab", tip: "Every number, chart and control" },
  ];
  return (
    <div className="view-switch" role="group" aria-label="View">
      {opts.map((o) => (
        <button key={o.id} type="button" aria-pressed={view === o.id} className={view === o.id ? "on" : undefined} title={o.tip} onClick={() => setView(o.id)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

function Toasts() {
  const toasts = useApp((s) => s.toasts);
  const dismiss = useApp((s) => s.dismissToast);
  return (
    <div className="toasts" role="status">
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
  const editor = useApp((s) => s.editor);
  const setWorkspace = useApp((s) => s.setWorkspace);
  const howItWorks = useHowItWorks();

  useEffect(() => {
    void useApp
      .getState()
      .init()
      .then(() => {
        startTrainingSync();
        startTrainSelectionSync();
      });
    // Choices of robots or courses that were deleted fall back to others.
    const offLibrary = useApp.subscribe((s, p) => {
      if (s.libraryLoaded && (s.robots !== p.robots || s.courses !== p.courses || !p.libraryLoaded)) reconcileWithLibrary(s.robots, s.courses);
    });
    const warn = (e: BeforeUnloadEvent) => {
      if (editorHasChanges()) e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => {
      offLibrary();
      window.removeEventListener("beforeunload", warn);
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // 1 and 2 (or Alt+1, Alt+2) switch tabs; from an editor they go back first.
      if ((e.key === "1" || e.key === "2") && !e.ctrlKey && !e.metaKey && (e.altKey || !isTyping())) {
        if (useApp.getState().editor && !e.altKey) return; // the editors use plain keys
        e.preventDefault();
        const to = WORKSPACES[Number(e.key) - 1].id;
        void leaveEditor().then((ok) => ok && setWorkspace(to));
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (!useApp.getState().editor) return;
        if (isTyping()) (document.activeElement as HTMLElement).blur();
        void saveEditor();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setWorkspace]);

  return (
    <div className="app">
      {editor ? (
        <EditorScreen kind={editor} />
      ) : (
        <>
          <header className="topbar">
            <div className="wordmark" aria-label="Tobor">
              tobor
            </div>
            <nav className="tabs" aria-label="Tabs">
              {WORKSPACES.map((w) => (
                <Tip key={w.id} text={`${w.desc} (key ${w.key})`}>
                  <button type="button" className={`tab-pill${workspace === w.id ? " on" : ""}`} aria-current={workspace === w.id ? "page" : undefined} onClick={() => setWorkspace(w.id)}>
                    {w.label}
                  </button>
                </Tip>
              ))}
            </nav>
            <div className="spacer" />
            <TrainingIndicator />
            <Tip text="How it works">
              <button type="button" className="round-btn hiw-btn" aria-label="How it works" onClick={() => howItWorks.show()}>
                ?
              </button>
            </Tip>
            <ConnectionBadge />
            <ViewSwitch />
          </header>
          <main className="body">
            {workspace === "train" && <TrainWorkspace />}
            {workspace === "race" && <RaceWorkspace />}
          </main>
        </>
      )}
      <Toasts />
      <LeaveDialog />
      {howItWorks.open && <HowItWorks onClose={howItWorks.hide} />}
    </div>
  );
}
