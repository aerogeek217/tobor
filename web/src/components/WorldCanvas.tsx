// The shared world canvas: DPR-crisp backing store, pan (middle-drag,
// space-drag, two-finger scroll), zoom toward the cursor (wheel / pinch /
// Ctrl+wheel), redraw on demand. Tools receive pointer events in world units.
import { useCallback, useEffect, useRef, type ReactNode } from "react";
import type { Vec2 } from "../api/types";
import { panBy, screenToWorld, zoomAt, type Viewport } from "../render/viewport";

export interface CanvasPointer {
  world: Vec2;
  screen: Vec2;
  event: PointerEvent | MouseEvent;
}

export interface CanvasHandlers {
  down?(p: CanvasPointer): void;
  move?(p: CanvasPointer): void;
  up?(p: CanvasPointer): void;
  leave?(): void;
  doubleClick?(p: CanvasPointer): void;
  contextMenu?(p: CanvasPointer): void;
}

interface Props {
  view: Viewport;
  onView(v: Viewport): void;
  draw(ctx: CanvasRenderingContext2D, view: Viewport): void;
  handlers?: CanvasHandlers;
  /** Register an invalidation callback; return an unsubscribe function. */
  subscribe?(invalidate: () => void): () => void;
  /** Redraw every animation frame (live playback). */
  continuous?: boolean;
  cursor?: string;
  children?: ReactNode;
}

/** True while the keyboard belongs to a field, so key shortcuts must leave it alone. */
const isTyping = () => {
  const el = document.activeElement as HTMLElement | null;
  if (!el) return false;
  // A slider keeps the focus after it is dragged but takes no typing.
  if (el.tagName === "INPUT") return (el as HTMLInputElement).type !== "range";
  return el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable;
};

export function WorldCanvas({ view, onView, draw, handlers, subscribe, continuous, cursor, children }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef(view);
  const drawRef = useRef(draw);
  const handlersRef = useRef(handlers);
  const onViewRef = useRef(onView);
  const dirty = useRef(true);
  const pan = useRef<{ x: number; y: number } | null>(null);
  const space = useRef(false);

  viewRef.current = view;
  drawRef.current = draw;
  handlersRef.current = handlers;
  onViewRef.current = onView;

  const invalidate = useCallback(() => {
    dirty.current = true;
  }, []);

  // Any re-render of the owner may change what is drawn (tool state, overlays).
  useEffect(invalidate);
  useEffect(() => (subscribe ? subscribe(invalidate) : undefined), [subscribe, invalidate]);

  // Render loop.
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const c = canvasRef.current;
      if (!c || (!dirty.current && !continuous)) return;
      dirty.current = false;
      const ctx = c.getContext("2d");
      if (ctx) drawRef.current(ctx, viewRef.current);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [continuous]);

  // Size tracking.
  useEffect(() => {
    const wrap = wrapRef.current!;
    const ro = new ResizeObserver(() => {
      const r = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const c = canvasRef.current!;
      const w = Math.max(1, Math.round(r.width));
      const h = Math.max(1, Math.round(r.height));
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
      const v = viewRef.current;
      if (v.width !== w || v.height !== h || v.dpr !== dpr) onViewRef.current({ ...v, width: w, height: h, dpr });
      dirty.current = true;
    });
    ro.observe(wrap);
    return () => ro.disconnect();
  }, []);

  // Space-to-pan.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Space" && !isTyping()) {
        space.current = true;
        if (canvasRef.current) canvasRef.current.style.cursor = "grab";
        e.preventDefault();
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        space.current = false;
        if (canvasRef.current) canvasRef.current.style.cursor = "";
      }
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  // Wheel: zoom for mouse wheels / pinch / ctrl, pan for two-finger scroll.
  useEffect(() => {
    const c = canvasRef.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = c.getBoundingClientRect();
      const s = { x: e.clientX - r.left, y: e.clientY - r.top };
      const v = viewRef.current;
      const lineMode = e.deltaMode === 1;
      const mouseLike = lineMode || (e.deltaX === 0 && Math.abs(e.deltaY) >= 50 && Number.isInteger(e.deltaY));
      if (e.ctrlKey || mouseLike) {
        const dy = lineMode ? e.deltaY * 33 : e.deltaY;
        const k = e.ctrlKey && !mouseLike ? 0.01 : 0.0015;
        onViewRef.current(zoomAt(v, s, Math.exp(-dy * k)));
      } else {
        onViewRef.current(panBy(v, -e.deltaX, -e.deltaY));
      }
    };
    c.addEventListener("wheel", onWheel, { passive: false });
    return () => c.removeEventListener("wheel", onWheel);
  }, []);

  const toPointer = (e: PointerEvent | MouseEvent): CanvasPointer => {
    const r = canvasRef.current!.getBoundingClientRect();
    const screen = { x: e.clientX - r.left, y: e.clientY - r.top };
    return { screen, world: screenToWorld(viewRef.current, screen), event: e };
  };

  return (
    <div className="canvas-wrap" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        style={{ cursor }}
        onPointerDown={(e) => {
          const ne = e.nativeEvent;
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          if (e.button === 1 || (e.button === 0 && space.current)) {
            e.preventDefault();
            pan.current = { x: e.clientX, y: e.clientY };
            canvasRef.current!.style.cursor = "grabbing";
            return;
          }
          if (e.button !== 0) return;
          (document.activeElement as HTMLElement | null)?.blur?.();
          handlersRef.current?.down?.(toPointer(ne));
          dirty.current = true;
        }}
        onPointerMove={(e) => {
          if (pan.current) {
            const dx = e.clientX - pan.current.x;
            const dy = e.clientY - pan.current.y;
            pan.current = { x: e.clientX, y: e.clientY };
            onViewRef.current(panBy(viewRef.current, dx, dy));
            return;
          }
          handlersRef.current?.move?.(toPointer(e.nativeEvent));
          dirty.current = true;
        }}
        onPointerUp={(e) => {
          if (pan.current) {
            pan.current = null;
            canvasRef.current!.style.cursor = space.current ? "grab" : "";
            return;
          }
          if (e.button !== 0) return;
          handlersRef.current?.up?.(toPointer(e.nativeEvent));
          dirty.current = true;
        }}
        onPointerLeave={() => {
          handlersRef.current?.leave?.();
          dirty.current = true;
        }}
        onDoubleClick={(e) => handlersRef.current?.doubleClick?.(toPointer(e.nativeEvent))}
        onContextMenu={(e) => {
          e.preventDefault();
          handlersRef.current?.contextMenu?.(toPointer(e.nativeEvent));
        }}
        onAuxClick={(e) => e.preventDefault()}
      />
      {children}
    </div>
  );
}

export { isTyping };
