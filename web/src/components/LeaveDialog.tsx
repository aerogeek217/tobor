// "Unsaved changes": save, discard, or stay. Asked when leaving an editor
// (or replacing its document) with changes that would be lost.
import { useEffect, useRef } from "react";
import { answerLeave, useLeaveAsk } from "../state/editor";

export function LeaveDialog() {
  const asking = useLeaveAsk((s) => s.asking);
  const saveRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!asking) return;
    saveRef.current?.focus();
    const k = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      answerLeave("stay");
    };
    window.addEventListener("keydown", k, true);
    return () => window.removeEventListener("keydown", k, true);
  }, [asking]);
  if (!asking) return null;
  return (
    <div className="modal-backdrop" onClick={() => answerLeave("stay")}>
      <div className="modal leave-dialog" role="alertdialog" aria-modal="true" aria-labelledby="leave-title" onClick={(e) => e.stopPropagation()}>
        <h2 id="leave-title">Unsaved changes to {asking.name}</h2>
        <div className="leave-btns">
          <button type="button" className="pill" onClick={() => answerLeave("stay")}>
            Stay
          </button>
          <button type="button" className="pill danger" onClick={() => answerLeave("discard")}>
            Discard
          </button>
          <button type="button" ref={saveRef} className="pill primary" onClick={() => answerLeave("save")}>
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
