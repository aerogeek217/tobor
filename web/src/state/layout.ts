// Window-size breakpoints and the two slide-over drawers used at narrow widths.
//
//   ≥ 1200 px  everything side by side; the library's remembered
//              expanded/collapsed preference applies.
//   < 1200 px  the library is a slide-over drawer (opened from its rail button).
//   < 1000 px  the right-hand panel is a slide-over drawer too, with a toggle
//              strip at the right edge; the canvas takes the full width.
//   <  900 px  top bar: Revert and the next-step button move into a "more" menu.
// Below 800 px the page falls back to scrolling sideways.
//
// The breakpoints are read from the same media queries styles.css uses, so the
// styles and the components can never disagree about which layout is in force.
import { create } from "zustand";

/** Keep these identical to the @media conditions in styles.css. */
const BELOW_WIDE = "(max-width: 1199.98px)";
const BELOW_COMPACT = "(max-width: 999.98px)";
const BELOW_NARROW = "(max-width: 899.98px)";

interface Breakpoints {
  /** 1200 px and up. */
  wide: boolean;
  /** Below 1000 px. */
  compact: boolean;
  /** Below 900 px. */
  narrow: boolean;
}

interface LayoutState extends Breakpoints {
  /** Library drawer open (only when not wide). */
  libraryDrawer: boolean;
  /** Right-hand panel drawer open (only when compact). */
  panelDrawer: boolean;
  set(p: Partial<LayoutState>): void;
}

const queries =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? { belowWide: window.matchMedia(BELOW_WIDE), belowCompact: window.matchMedia(BELOW_COMPACT), belowNarrow: window.matchMedia(BELOW_NARROW) }
    : null;

function read(): Breakpoints {
  if (!queries) return { wide: true, compact: false, narrow: false };
  return { wide: !queries.belowWide.matches, compact: queries.belowCompact.matches, narrow: queries.belowNarrow.matches };
}

export const useLayout = create<LayoutState>()((set) => ({
  ...read(),
  libraryDrawer: false,
  panelDrawer: false,
  set: (p) => set(p),
}));

function sync() {
  const now = read();
  const s = useLayout.getState();
  if (now.wide === s.wide && now.compact === s.compact && now.narrow === s.narrow) return;
  // Leaving a drawer's range closes it, so it is not found open later.
  s.set({
    ...now,
    libraryDrawer: now.wide ? false : s.libraryDrawer,
    panelDrawer: now.compact ? s.panelDrawer : false,
  });
}

if (queries) {
  // "change" fires exactly when a query flips; "resize" is a second chance.
  for (const q of Object.values(queries)) q.addEventListener("change", sync);
  window.addEventListener("resize", sync);
}

export const selectWide = (s: LayoutState) => s.wide;
export const selectCompact = (s: LayoutState) => s.compact;
export const selectNarrow = (s: LayoutState) => s.narrow;
