// The right-hand panel of every workspace. Beside the canvas from 1000 px up;
// below that a slide-over drawer, opened and closed by a labelled strip at the
// right edge, so the canvas or arena keeps the full width. Escape (with focus
// in the panel) closes it. Focus is not trapped.
import { useEffect, useRef, type ReactNode } from "react";
import { selectCompact, useLayout } from "../state/layout";
import { Tip } from "./Tip";

export function Inspector({ label, children }: { label: string; children: ReactNode }) {
  const compact = useLayout(selectCompact);
  const open = useLayout((s) => s.panelDrawer);
  const ref = useRef<HTMLElement | null>(null);
  const toggle = useRef<HTMLButtonElement | null>(null);
  const set = (v: boolean) => useLayout.getState().set({ panelDrawer: v, libraryDrawer: false });

  useEffect(() => {
    if (!compact || !open) return;
    const k = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      const a = document.activeElement;
      if (a && (ref.current?.contains(a) || a === toggle.current)) {
        set(false);
        toggle.current?.focus();
      }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [compact, open]);

  if (!compact) return <aside className="inspector">{children}</aside>;
  return (
    <>
      <div className="panel-strip">
        <Tip text={open ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}>
          <button ref={toggle} className={`panel-toggle${open ? " on" : ""}`} aria-expanded={open} onClick={() => set(!open)}>
            <span className="chev">{open ? "›" : "‹"}</span>
            <span className="vlabel">{label}</span>
          </button>
        </Tip>
      </div>
      <aside ref={ref} className={`inspector drawer${open ? " open" : ""}`} inert={!open} aria-label={label}>
        {children}
      </aside>
    </>
  );
}
