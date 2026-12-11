// Compact inspector controls.
import { useEffect, useRef, useState, type ReactNode } from "react";

interface NumberFieldProps {
  label?: ReactNode;
  value: number;
  onChange(v: number): void;
  /** Called when a scrub-drag starts/ends, so edits can be grouped in one undo step. */
  onScrubStart?(): void;
  onScrubEnd?(): void;
  unit?: string;
  min?: number;
  max?: number;
  step?: number;
  /** Decimal places shown. */
  precision?: number;
  disabled?: boolean;
  title?: string;
}

/**
 * Numeric input: type and press Enter (or blur) to commit, arrow keys to
 * nudge (Shift ×10), or drag the label horizontally to scrub.
 */
export function NumberField(p: NumberFieldProps) {
  const precision = p.precision ?? 3;
  const fmt = (v: number) => (Number.isFinite(v) ? String(Number(v.toFixed(precision))) : "");
  const [text, setText] = useState(fmt(p.value));
  const [focused, setFocused] = useState(false);
  const scrub = useRef<{ x: number; v: number } | null>(null);

  useEffect(() => {
    if (!focused) setText(fmt(p.value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.value, focused, precision]);

  const clamp = (v: number) => Math.min(p.max ?? Infinity, Math.max(p.min ?? -Infinity, v));
  const commit = (raw: string) => {
    const v = Number(raw.replace(",", "."));
    if (raw.trim() === "" || !Number.isFinite(v)) {
      setText(fmt(p.value));
      return;
    }
    const c = clamp(v);
    if (c !== p.value) p.onChange(c);
    setText(fmt(c));
  };
  const parsed = Number(text);
  const invalid = focused && text.trim() !== "" && !Number.isFinite(parsed);
  const step = p.step ?? 0.01;

  return (
    <label className="field" title={p.title}>
      {p.label !== undefined && <span className="label">{p.label}</span>}
      <span className={`num${invalid ? " invalid" : ""}`}>
        <span
          className="scrub"
          onPointerDown={(e) => {
            if (p.disabled) return;
            e.preventDefault();
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
            scrub.current = { x: e.clientX, v: p.value };
            p.onScrubStart?.();
          }}
          onPointerMove={(e) => {
            if (!scrub.current) return;
            const dx = e.clientX - scrub.current.x;
            const raw = scrub.current.v + Math.round(dx / 3) * step * (e.shiftKey ? 10 : 1);
            const v = clamp(Number(raw.toFixed(6)));
            if (v !== p.value) p.onChange(v);
          }}
          onPointerUp={() => {
            if (!scrub.current) return;
            scrub.current = null;
            p.onScrubEnd?.();
          }}
        >
          ⋮
        </span>
        <input
          value={text}
          disabled={p.disabled}
          inputMode="decimal"
          onFocus={(e) => {
            setFocused(true);
            e.target.select();
          }}
          onBlur={(e) => {
            setFocused(false);
            commit(e.target.value);
          }}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              commit(text);
              (e.target as HTMLInputElement).blur();
            } else if (e.key === "Escape") {
              setText(fmt(p.value));
              (e.target as HTMLInputElement).blur();
            } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              const d = (e.key === "ArrowUp" ? 1 : -1) * step * (e.shiftKey ? 10 : 1);
              const v = clamp(Number((p.value + d).toFixed(6)));
              p.onChange(v);
              setText(fmt(v));
            }
            e.stopPropagation();
          }}
        />
        {p.unit && <span className="unit">{p.unit}</span>}
      </span>
    </label>
  );
}

export function TextField(p: { label?: ReactNode; value: string; onChange(v: string): void; placeholder?: string }) {
  const [text, setText] = useState(p.value);
  useEffect(() => setText(p.value), [p.value]);
  return (
    <label className="field">
      {p.label !== undefined && <span className="label">{p.label}</span>}
      <input
        className="text-input"
        value={text}
        placeholder={p.placeholder}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => text !== p.value && p.onChange(text)}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") {
            setText(p.value);
            (e.target as HTMLInputElement).blur();
          }
          e.stopPropagation();
        }}
      />
    </label>
  );
}

export function Switch(p: { checked: boolean; onChange(v: boolean): void; label?: ReactNode; disabled?: boolean; title?: string }) {
  return (
    <label className="switch" title={p.title}>
      <input type="checkbox" checked={p.checked} disabled={p.disabled} onChange={(e) => p.onChange(e.target.checked)} />
      <span className="track" />
      {p.label}
    </label>
  );
}

export function Segmented<T extends string>(p: {
  value: T;
  options: Array<{ value: T; label: ReactNode; title?: string; disabled?: boolean }>;
  onChange(v: T): void;
  full?: boolean;
  accent?: boolean;
}) {
  return (
    <div className={`seg${p.full ? " full" : ""}`}>
      {p.options.map((o) => (
        <button
          key={o.value}
          type="button"
          title={o.title}
          disabled={o.disabled}
          className={`${o.value === p.value ? "on" : ""}${p.accent ? " accent" : ""}`}
          onClick={() => p.onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Section(p: {
  title: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(p.defaultOpen ?? true);
  if (!p.collapsible) {
    return (
      <div className="section">
        <div className="section-head">
          <h3>{p.title}</h3>
          {p.right}
        </div>
        {p.children}
      </div>
    );
  }
  return (
    <div className={`section collapsible${open ? " open" : ""}`}>
      <div className="section-head" onClick={() => setOpen(!open)}>
        <h3>{p.title}</h3>
        <span className="section-right">
          {p.right}
          <button
            type="button"
            className="section-chev"
            aria-expanded={open}
            aria-label={open ? "Fold" : "Unfold"}
            onClick={(e) => {
              e.stopPropagation();
              setOpen(!open);
            }}
          >
            <svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" style={{ transform: open ? "rotate(180deg)" : "none", transition: "transform .15s" }}>
              <path d="m6 9 6 6 6-6" />
            </svg>
          </button>
        </span>
      </div>
      {open && p.children}
    </div>
  );
}

export const deg = (rad: number) => (rad * 180) / Math.PI;
export const rad = (d: number) => (d * Math.PI) / 180;
