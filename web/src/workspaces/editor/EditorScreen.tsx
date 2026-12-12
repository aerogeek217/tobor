// The robot or course editor as a full-screen sub-screen: a top bar with
// Back, the name (editable in place), the unsaved dot, Save, Revert and a
// small menu (Duplicate, Delete, and the next step), over the editor itself.
import { useEffect, useRef, useState } from "react";
import { selectServerReady, useApp } from "../../state/appStore";
import { useRobotEditor } from "../../state/robotStore";
import { useCourseEditor } from "../../state/courseStore";
import { canRevert, isDirty } from "../../state/docStore";
import { deleteInEditor, duplicateInEditor, leaveEditor, saveEditor } from "../../state/editor";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { hasErrors, validateRobot } from "../../model/validate";
import { trainThisRobot, watchOnThisCourse } from "../train/links";
import { BuildWorkspace } from "../build/BuildWorkspace";
import { CourseWorkspace } from "../course/CourseWorkspace";
import { ConnectionBadge } from "../../components/ConnectionBadge";

function useDoc(kind: "robot" | "course") {
  const robotName = useRobotEditor((s) => s.history.present.name);
  const courseName = useCourseEditor((s) => s.history.present.name);
  const robotDirty = useRobotEditor(isDirty);
  const courseDirty = useCourseEditor(isDirty);
  const robotRevert = useRobotEditor(canRevert);
  const courseRevert = useCourseEditor(canRevert);
  const robotId = useRobotEditor((s) => s.history.present.id);
  const courseId = useCourseEditor((s) => s.history.present.id);
  const inLibrary = useApp((s) => (kind === "robot" ? s.robots.some((r) => r.id === robotId) : s.courses.some((c) => c.id === courseId)));
  return kind === "robot"
    ? { name: robotName, dirty: robotDirty, revertable: robotRevert, inLibrary, rename: (n: string) => useRobotEditor.getState().apply((d) => ({ ...d, name: n })), revert: () => useRobotEditor.getState().revert() }
    : { name: courseName, dirty: courseDirty, revertable: courseRevert, inLibrary, rename: (n: string) => useCourseEditor.getState().apply((d) => ({ ...d, name: n })), revert: () => useCourseEditor.getState().revert() };
}

/** The name, edited in place: Enter or leaving the field keeps it, Escape goes back. */
function NameField({ name, onRename, what }: { name: string; onRename(n: string): void; what: string }) {
  const [text, setText] = useState(name);
  useEffect(() => setText(name), [name]);
  const commit = () => {
    const t = text.trim();
    if (t && t !== name) onRename(t);
    else setText(name);
  };
  return (
    <input
      className="name-field"
      value={text}
      aria-label={`${what} name`}
      size={Math.max(8, Math.min(28, text.length + 1))}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === "Enter") (e.target as HTMLInputElement).blur();
        if (e.key === "Escape") {
          setText(name);
          setTimeout(() => (e.target as HTMLInputElement).blur());
        }
      }}
    />
  );
}

function EditorMenu({ kind, inLibrary }: { kind: "robot" | "course"; inLibrary: boolean }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const ready = useApp(selectServerReady);
  const robot = useRobotEditor((s) => s.history.present);
  const invalid = kind === "robot" && (robot.parts.length === 0 || hasErrors(validateRobot(robot, { hints: false })));
  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => !ref.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      ref.current?.querySelector<HTMLButtonElement>("button")?.focus();
    };
    window.addEventListener("pointerdown", down);
    window.addEventListener("keydown", key);
    ref.current?.querySelector<HTMLButtonElement>(".menu-pop button")?.focus();
    return () => {
      window.removeEventListener("pointerdown", down);
      window.removeEventListener("keydown", key);
    };
  }, [open]);
  const act = (fn: () => unknown) => () => {
    setOpen(false);
    void fn();
  };
  return (
    <div className="pk" ref={ref}>
      <button type="button" className="round-btn" aria-label="More" title="More" aria-haspopup="true" aria-expanded={open} onClick={() => setOpen(!open)}>
        ⋯
      </button>
      {open && (
        <div className="pk-pop right menu-pop" role="menu">
          <button type="button" role="menuitem" className="pk-new-item" disabled={!inLibrary} title={inLibrary ? undefined : "Save it first"} onClick={act(duplicateInEditor)}>
            {Icon.copy} Duplicate
          </button>
          <button type="button" role="menuitem" className="pk-new-item danger" onClick={act(deleteInEditor)}>
            {Icon.trash} Delete
          </button>
          <div className="pk-divider" />
          {kind === "robot" ? (
            <button type="button" role="menuitem" className="pk-new-item" disabled={!ready || invalid} title={!ready ? "Training needs the Tobor server" : invalid ? "Fix the robot's errors first (see Issues)" : "Save if needed, then show its brain (or train one)"} onClick={act(trainThisRobot)}>
              Train this robot ›
            </button>
          ) : (
            <button type="button" role="menuitem" className="pk-new-item" title="Save if needed, then watch the chosen brain on it" onClick={act(watchOnThisCourse)}>
              Watch on this course ›
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export function EditorScreen({ kind }: { kind: "robot" | "course" }) {
  const d = useDoc(kind);
  const what = kind === "robot" ? "Robot" : "Course";
  return (
    <div className="editor-screen">
      <header className="topbar editor-bar">
        <button type="button" className="pill back-pill" onClick={() => void leaveEditor()} aria-label="Back">
          <span aria-hidden="true">‹</span> Back
        </button>
        <span className="editor-kind">{what}</span>
        <NameField name={d.name} onRename={d.rename} what={what} />
        {d.dirty && <span className="dirty-dot" role="img" aria-label="Unsaved changes" title="Unsaved changes" />}
        <Tip text="Save (Ctrl+S)">
          <button type="button" className={`pill${d.dirty ? " primary" : ""}`} onClick={() => void saveEditor()}>
            {Icon.save} Save
          </button>
        </Tip>
        {d.revertable && (
          <Tip text="Go back to the saved version (Ctrl+Z brings the changes back)">
            <button type="button" className="pill quiet" onClick={d.revert}>
              {Icon.undo} Revert
            </button>
          </Tip>
        )}
        <EditorMenu kind={kind} inLibrary={d.inLibrary} />
        <div className="spacer" />
        <ConnectionBadge />
      </header>
      <div className="editor-body">{kind === "robot" ? <BuildWorkspace /> : <CourseWorkspace />}</div>
    </div>
  );
}
