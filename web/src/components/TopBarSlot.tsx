// A place in the top bar that the screen below fills: the Train workspace
// draws its robot picker, its training and the Body search switch there, so the bar and the
// screen's own controls share one row instead of two.
import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";

const useSlot = create<{ el: HTMLElement | null }>(() => ({ el: null }));

// One function for every render, so React hands the element over once and
// what is drawn in it (an open picker, say) is never taken down in between.
const place = (el: HTMLElement | null) => {
  if (useSlot.getState().el !== el) useSlot.setState({ el });
};

/** The place, in the top bar. */
export function TopBarSlot() {
  return <div className="topbar-slot" ref={place} />;
}

/** Draws `children` in the top bar's place (nothing while there is no top bar). */
export function InTopBar({ children }: { children: ReactNode }) {
  const el = useSlot((s) => s.el);
  return el ? createPortal(children, el) : null;
}
