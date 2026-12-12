// A bar between two panels, one above the other, that is dragged up or down
// to give one of them more room. While it is dragged the new height goes
// straight to the page (no redraw of the panels); it is handed over once, on
// release. Arrow keys move it too; a double click returns the usual height.
import { useRef } from "react";
import { Tip } from "./Tip";

export function SplitHandle(p: {
  label: string;
  tip: string;
  /** The height now, px, read when a drag or key press starts. */
  measure(): number;
  /** The lowest and tallest it may be, given the height now. */
  range(now: number): { min: number; max: number };
  /** Called on every move: show this height, do not keep it yet. */
  onDrag(px: number): void;
  /** The height to keep; null for the usual one. */
  onCommit(px: number | null): void;
}) {
  const drag = useRef<{ y: number; from: number; min: number; max: number; last: number } | null>(null);
  const clamp = (v: number, min: number, max: number) => Math.round(Math.min(max, Math.max(min, v)));
  const step = (by: number) => {
    const now = p.measure();
    const { min, max } = p.range(now);
    const next = clamp(now + by, min, max);
    p.onDrag(next);
    p.onCommit(next);
  };
  return (
    <Tip text={p.tip}>
      <div
        className="split-handle"
        role="separator"
        aria-orientation="horizontal"
        aria-label={p.label}
        tabIndex={0}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          const from = p.measure();
          drag.current = { y: e.clientY, from, ...p.range(from), last: from };
          e.currentTarget.setPointerCapture(e.pointerId);
          e.currentTarget.classList.add("dragging");
          e.preventDefault();
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          d.last = clamp(d.from + e.clientY - d.y, d.min, d.max);
          p.onDrag(d.last);
        }}
        onPointerUp={(e) => {
          const d = drag.current;
          drag.current = null;
          e.currentTarget.classList.remove("dragging");
          if (d && d.last !== d.from) p.onCommit(d.last);
        }}
        onPointerCancel={(e) => {
          const d = drag.current;
          drag.current = null;
          e.currentTarget.classList.remove("dragging");
          if (d) p.onDrag(d.from);
        }}
        onDoubleClick={() => p.onCommit(null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowUp") step(-24);
          else if (e.key === "ArrowDown") step(24);
          else if (e.key === "Home") p.onCommit(null);
          else return;
          e.preventDefault();
        }}
      >
        <i />
      </div>
    </Tip>
  );
}
