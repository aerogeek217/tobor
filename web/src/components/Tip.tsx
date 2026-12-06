// The app's one tooltip. Explanations live here, not as sentences on the
// page: <Tip> wraps a control (button, input, row) and shows its explanation
// on hover or keyboard focus; <InfoTip> is a small, quiet marker placed beside
// a label or heading. Appears after ~150 ms, stays inside the viewport, wraps
// at a readable width, and dismisses on Escape or pointer leave.
import { cloneElement, isValidElement, useCallback, useEffect, useRef, useState, type ReactElement, type ReactNode } from "react";
import { createPortal } from "react-dom";

const DELAY_MS = 150;
const MAX_W = 280;
const GAP = 8;

interface Placement {
  left: number;
  top: number;
}

function place(anchor: DOMRect, tip: { w: number; h: number }): Placement {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  let left = anchor.left + anchor.width / 2 - tip.w / 2;
  left = Math.max(8, Math.min(vw - tip.w - 8, left));
  // Below by default; above when there is no room below.
  let top = anchor.bottom + GAP;
  if (top + tip.h > vh - 8) top = Math.max(8, anchor.top - GAP - tip.h);
  return { left, top };
}

function useTip(text: ReactNode) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<Placement | null>(null);
  const anchor = useRef<HTMLElement | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const show = useCallback((el: HTMLElement) => {
    anchor.current = el;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => setOpen(true), DELAY_MS);
  }, []);
  const hide = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    setOpen(false);
    setPos(null);
  }, []);

  // Position once the tip has rendered (its size is known).
  useEffect(() => {
    if (!open || !anchor.current || !tipRef.current) return;
    const r = anchor.current.getBoundingClientRect();
    const t = tipRef.current.getBoundingClientRect();
    setPos(place(r, { w: t.width, h: t.height }));
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => e.key === "Escape" && hide();
    window.addEventListener("keydown", k);
    window.addEventListener("scroll", hide, true);
    return () => {
      window.removeEventListener("keydown", k);
      window.removeEventListener("scroll", hide, true);
    };
  }, [open, hide]);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  const bubble =
    open && text
      ? createPortal(
          <div ref={tipRef} className="tip-bubble" role="tooltip" style={{ maxWidth: MAX_W, left: pos?.left ?? -9999, top: pos?.top ?? -9999, visibility: pos ? "visible" : "hidden" }}>
            {text}
          </div>,
          document.body,
        )
      : null;
  return { show, hide, bubble };
}

/**
 * Wrap one element (a button, input, row…) so it shows `text` on hover and on
 * keyboard focus. The child keeps its own handlers.
 */
export function Tip({ text, children }: { text: ReactNode; children: ReactElement }) {
  const { show, hide, bubble } = useTip(text);
  if (!isValidElement(children) || !text) return children;
  const p = children.props as Record<string, ((e: unknown) => void) | undefined>;
  const chain =
    (own: ((e: unknown) => void) | undefined, mine: (e: { currentTarget: EventTarget }) => void) =>
    (e: { currentTarget: EventTarget }) => {
      own?.(e);
      mine(e);
    };
  return (
    <>
      {cloneElement(children as ReactElement<Record<string, unknown>>, {
        onPointerEnter: chain(p.onPointerEnter, (e) => show(e.currentTarget as HTMLElement)),
        onPointerLeave: chain(p.onPointerLeave, hide),
        onFocus: chain(p.onFocus, (e) => show(e.currentTarget as HTMLElement)),
        onBlur: chain(p.onBlur, hide),
        onPointerDown: chain(p.onPointerDown, hide),
      })}
      {bubble}
    </>
  );
}

/** A small, quiet "i" beside a label or heading that explains it. Focusable. */
export function InfoTip({ text }: { text: ReactNode }) {
  const { show, hide, bubble } = useTip(text);
  return (
    <>
      <span
        className="info-tip"
        tabIndex={0}
        aria-label="More information"
        onPointerEnter={(e) => show(e.currentTarget)}
        onPointerLeave={hide}
        onFocus={(e) => show(e.currentTarget)}
        onBlur={hide}
        onClick={(e) => e.stopPropagation()}
      >
        i
      </span>
      {bubble}
    </>
  );
}
