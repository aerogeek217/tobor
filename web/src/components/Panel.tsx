// A Lab panel: a 44 px header (title, info tooltip, a mono meta line, a
// chevron) over its content. Collapsed, it is its header alone with the
// chevron pointing right and no other text. Open or closed is remembered by id.
import type { ReactNode } from "react";
import { panelOpen, usePanels } from "../state/view";
import { InfoTip } from "./Tip";

export function Panel(p: {
  /** Remembers open / closed under this id. */
  id: string;
  title: string;
  tip?: ReactNode;
  meta?: ReactNode;
  /** Controls in the header, shown while open. */
  right?: ReactNode;
  defaultOpen?: boolean;
  /** Takes the free height of its column (the arena). */
  grow?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const stored = usePanels((s) => s.open);
  const open = panelOpen(stored, p.id, p.defaultOpen ?? true);
  const toggle = () => usePanels.getState().setOpen(p.id, !open);
  return (
    <section className={`panel${open ? " open" : ""}${p.grow && open ? " grow" : ""}${p.className ? ` ${p.className}` : ""}`} aria-label={p.title}>
      <div className="panel-head" onClick={toggle}>
        <h3 className="panel-title">{p.title}</h3>
        {open && p.tip && (
          <span className="panel-tip" onClick={(e) => e.stopPropagation()}>
            <InfoTip text={p.tip} />
          </span>
        )}
        <span className="panel-meta">{open ? p.meta : null}</span>
        {open && p.right && (
          <span className="panel-right" onClick={(e) => e.stopPropagation()}>
            {p.right}
          </span>
        )}
        <button
          type="button"
          className="panel-chev"
          aria-expanded={open}
          aria-label={p.title}
          onClick={(e) => {
            e.stopPropagation();
            toggle();
          }}
        >
          <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
            {open ? <path d="M6 9l6 6 6-6" /> : <path d="M9 6l6 6-6 6" />}
          </svg>
        </button>
      </div>
      {open && <div className="panel-body">{p.children}</div>}
    </section>
  );
}
