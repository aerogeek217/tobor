// The app's question dialog (state/ask.ts), in the look of the "unsaved
// changes" dialog: a title, a few short lines, the way out, then the answers.
// Escape or a click beside it is the way out.
import { useEffect, useRef } from "react";
import { answerAsk, useAsk } from "../state/ask";

export function AskDialog() {
  const q = useAsk((s) => s.question);
  const focusRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!q) return;
    focusRef.current?.focus();
    const k = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      answerAsk(null);
    };
    window.addEventListener("keydown", k, true);
    return () => window.removeEventListener("keydown", k, true);
  }, [q]);
  if (!q) return null;
  // A safe answer has the focus: the primary one, else the way out.
  const focusKey = q.choices.find((c) => c.tone === "primary")?.key ?? null;
  return (
    <div className="modal-backdrop" onClick={() => answerAsk(null)}>
      <div className="modal leave-dialog ask-dialog" role="alertdialog" aria-modal="true" aria-labelledby="ask-title" onClick={(e) => e.stopPropagation()}>
        <h2 id="ask-title">{q.title}</h2>
        {q.lines && q.lines.length > 0 && (
          <div className="ask-lines">
            {q.lines.map((l, i) => (
              <p key={i}>{l}</p>
            ))}
          </div>
        )}
        <div className="leave-btns">
          <button type="button" ref={focusKey === null ? focusRef : undefined} className="pill" onClick={() => answerAsk(null)}>
            {q.cancel ?? "Cancel"}
          </button>
          {q.choices.map((c) => (
            <button key={c.key} type="button" ref={c.key === focusKey ? focusRef : undefined} className={`pill${c.tone && c.tone !== "plain" ? ` ${c.tone}` : ""}`} onClick={() => answerAsk(c.key)}>
              {c.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
