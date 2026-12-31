import { useEffect } from "react";
import { useApp } from "./state/appStore";
import { editorHasChanges, saveEditor } from "./state/editor";
import { reconcileWithLibrary } from "./state/selections";
import { useView, type View } from "./state/view";
import { Tip } from "./components/Tip";
import { ConnectionBadge } from "./components/ConnectionBadge";
import { LeaveDialog } from "./components/LeaveDialog";
import { AskDialog } from "./components/AskDialog";
import { isTyping } from "./components/WorldCanvas";
import { TrainWorkspace } from "./workspaces/train/TrainWorkspace";
import { EditorScreen } from "./workspaces/editor/EditorScreen";
import { HowItWorks, useHowItWorks } from "./components/HowItWorks";
import { startTrainingSync } from "./workspaces/train/sync";
import { startTrainSelectionSync } from "./workspaces/train/trainSelection";
import { startCourseSync } from "./workspaces/train/courseChoice";
import { TopBarSlot } from "./components/TopBarSlot";

/** Play | Lab: watching and deciding, or every number. */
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
  const editor = useApp((s) => s.editor);
  const howItWorks = useHowItWorks();

  useEffect(() => {
    void useApp
      .getState()
      .init()
      .then(() => {
        startTrainingSync();
        startTrainSelectionSync();
        startCourseSync();
      });
    // Choices of robots or courses that were deleted fall back to others.
    const offLibrary = useApp.subscribe((s, p) => {
      if (s.libraryLoaded && (s.robots !== p.robots || s.courses !== p.courses || !p.libraryLoaded)) reconcileWithLibrary(s.robots, s.courses);
    });
    const warn = (e: BeforeUnloadEvent) => {
      // A field counts only once it is left.
      if (useApp.getState().editor && isTyping()) (document.activeElement as HTMLElement).blur();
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
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (!useApp.getState().editor) return;
        if (isTyping()) (document.activeElement as HTMLElement).blur();
        void saveEditor();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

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
            {/* The Train workspace's robot picker, its training and the Body search switch. */}
            <TopBarSlot />
            <div className="spacer" />
            <Tip text="How it works">
              <button type="button" className="round-btn hiw-btn" aria-label="How it works" onClick={() => howItWorks.show()}>
                ?
              </button>
            </Tip>
            <ConnectionBadge />
            <ViewSwitch />
          </header>
          <main className="body">
            <TrainWorkspace />
          </main>
        </>
      )}
      <Toasts />
      <LeaveDialog />
      <AskDialog />
      {howItWorks.open && <HowItWorks onClose={howItWorks.hide} />}
    </div>
  );
}
