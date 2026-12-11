// A pill button that opens a list under it: the robot and brain pickers, and
// small menus. Keyboard: Enter, Space or Down opens it; Up and Down move
// between the rows' main buttons (Home, End too); Enter picks; Tab reaches a
// row's own buttons (pencil, delete); Escape closes and returns to the pill.
import { useEffect, useRef, useState, type ReactNode } from "react";

/** A row's main button inside a picker: arrow keys move between these. */
export const PICK_ATTR = { "data-pick": "" } as const;

export function Picker({
  label,
  button,
  className = "",
  popClassName = "",
  children,
  disabled,
  align = "left",
}: {
  /** The pill's accessible name, e.g. "Robot: Walker". */
  label: string;
  /** The pill's content. */
  button: ReactNode;
  className?: string;
  popClassName?: string;
  /** The list; `close` closes it (after a pick). */
  children: (close: () => void) => ReactNode;
  disabled?: boolean;
  align?: "left" | "right";
}) {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const pop = useRef<HTMLDivElement>(null);

  const close = (refocus = true) => {
    setOpen(false);
    if (refocus) trigger.current?.focus();
  };

  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", down);
    // Land on the current row (or the first).
    const rows = pop.current ? Array.from(pop.current.querySelectorAll<HTMLElement>("[data-pick]")) : [];
    (rows.find((r) => r.getAttribute("aria-current") === "true") ?? rows[0])?.focus();
    return () => window.removeEventListener("pointerdown", down);
  }, [open]);

  const onPopKey = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const rows = Array.from(pop.current?.querySelectorAll<HTMLElement>("[data-pick]") ?? []).filter((r) => !(r as HTMLButtonElement).disabled);
    if (!rows.length) return;
    e.preventDefault();
    e.stopPropagation();
    const at = rows.findIndex((r) => r === document.activeElement || r.contains(document.activeElement));
    let next = 0;
    if (e.key === "End") next = rows.length - 1;
    else if (e.key === "ArrowDown") next = at < 0 ? 0 : Math.min(rows.length - 1, at + 1);
    else if (e.key === "ArrowUp") next = at < 0 ? rows.length - 1 : Math.max(0, at - 1);
    rows[next].focus();
  };

  return (
    <div className={`pk ${className}`} ref={wrap}>
      <button
        ref={trigger}
        type="button"
        className={`pill pk-btn${open ? " open" : ""}`}
        aria-haspopup="true"
        aria-expanded={open}
        aria-label={label}
        disabled={disabled}
        onClick={() => setOpen(!open)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" && !open) {
            e.preventDefault();
            setOpen(true);
          }
        }}
      >
        {button}
        <Chevron up={open} />
      </button>
      {open && (
        <div ref={pop} className={`pk-pop ${align} ${popClassName}`} onKeyDown={onPopKey}>
          {children(() => close())}
        </div>
      )}
    </div>
  );
}

export function Chevron({ up = false, right = false }: { up?: boolean; right?: boolean }) {
  return (
    <svg className="chev" aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
      <path d={right ? "M9 6l6 6-6 6" : up ? "M6 15l6-6 6 6" : "M6 9l6 6 6-6"} />
    </svg>
  );
}

export function PencilGlyph() {
  return (
    <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M17 3a2.83 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5L17 3z" />
    </svg>
  );
}

export function PlusGlyph({ size = 16 }: { size?: number }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

export function BrainGlyph() {
  return (
    <svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="var(--cool)" strokeWidth="2">
      <path d="M5 6 L12 12 L5 18 M12 12 H19" />
      <circle cx="5" cy="6" r="2.5" fill="var(--cool)" />
      <circle cx="5" cy="18" r="2.5" fill="var(--cool)" />
      <circle cx="12" cy="12" r="2.5" fill="var(--cool)" />
      <circle cx="19" cy="12" r="2.5" fill="var(--cool)" />
    </svg>
  );
}

export function DiceGlyph({ size = 30 }: { size?: number }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 7h4l10 10h4M3 17h4l3-3M14 10l3-3h4M18 4l3 3-3 3M18 14l3 3-3 3" />
    </svg>
  );
}

/** The round pencil beside a picker: edit what it shows. */
export function EditButton({ name, onClick, disabled }: { name: string; onClick(): void; disabled?: boolean }) {
  return (
    <button type="button" className="round-btn" aria-label={`Edit ${name}`} title={`Edit ${name}`} onClick={onClick} disabled={disabled}>
      <PencilGlyph />
    </button>
  );
}
