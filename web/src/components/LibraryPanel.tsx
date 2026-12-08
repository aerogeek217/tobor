import { useEffect, useMemo, useRef, useState } from "react";
import { selectWide, useLayout } from "../state/layout";
import { Tip } from "./Tip";
import type { CourseSpec, RobotSpec } from "../api/types";
import { missingStarterCourses, missingStarterRobots } from "../api/presets";
import { useApp } from "../state/appStore";
import { useRobotEditor } from "../state/robotStore";
import { useCourseEditor } from "../state/courseStore";
import * as lib from "../state/library";
import { Icon } from "./icons";
import { robotBounds } from "../model/robot";
import { boxCorners, moverShapeBounds } from "../model/moverShape";
import { boxInclude } from "../model/geometry";
import { courseBounds } from "../model/course";
import { useTrain } from "../workspaces/train/trainStore";
import { trainArena } from "../workspaces/train/arenaStore";
import { runArena } from "../workspaces/run/runStore";
import { setLibraryOpen } from "../state/appStore";
import { robotTraining, trainingShort, trainingText } from "../workspaces/train/robotStatus";

export function RobotThumb({ r }: { r: RobotSpec }) {
  const b = robotBounds(r);
  if (!Number.isFinite(b.minX)) return <svg className="lib-thumb" />;
  const w = Math.max(b.maxX - b.minX, 0.01);
  const h = Math.max(b.maxY - b.minY, 0.01);
  const s = Math.min(28 / w, 18 / h);
  const X = (x: number) => 15 + (x - (b.minX + b.maxX) / 2) * s;
  const Y = (y: number) => 10 - (y - (b.minY + b.maxY) / 2) * s;
  return (
    <svg className="lib-thumb" viewBox="0 0 30 20">
      {r.parts.map((p) =>
        p.shape.type === "capsule" ? (
          <line
            key={p.id}
            x1={X(p.shape.a.x)}
            y1={Y(p.shape.a.y)}
            x2={X(p.shape.b.x)}
            y2={Y(p.shape.b.y)}
            stroke={p.id === r.core ? "var(--accent)" : "var(--text-2)"}
            strokeWidth={Math.max(1, p.shape.radius * 2 * s)}
            strokeLinecap="round"
            opacity={0.85}
          />
        ) : (
          <circle key={p.id} cx={X(p.shape.center.x)} cy={Y(p.shape.center.y)} r={Math.max(0.8, p.shape.radius * s)} fill="var(--text-2)" opacity={0.85} />
        ),
      )}
    </svg>
  );
}

export function CourseThumb({ c }: { c: CourseSpec }) {
  const b = courseBounds(c);
  // Moving parts as placed count toward the picture's extent.
  for (const m of c.movers ?? []) {
    const sb = moverShapeBounds(m.shape);
    boxInclude(b, { x: sb.minX, y: sb.minY });
    boxInclude(b, { x: sb.maxX, y: sb.maxY });
  }
  const w = Math.max(b.maxX - b.minX, 0.01);
  const h = Math.max(b.maxY - b.minY, 0.01);
  const s = Math.min(28 / w, 14 / h, 28 / 4);
  const X = (x: number) => 1 + (x - b.minX) * s;
  const Y = (y: number) => 17 - (y - b.minY) * s;
  return (
    <svg className="lib-thumb" viewBox="0 0 30 20">
      {c.terrain.map((pl, i) => (
        <polyline key={i} points={pl.points.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")} fill="none" stroke="var(--text-2)" strokeWidth={1.2} />
      ))}
      {(c.movers ?? []).map((m) =>
        m.shape.type === "capsule" ? (
          <line
            key={`m${m.id}`}
            x1={X(m.shape.a.x)}
            y1={Y(m.shape.a.y)}
            x2={X(m.shape.b.x)}
            y2={Y(m.shape.b.y)}
            stroke="var(--cool)"
            strokeWidth={Math.max(1, m.shape.radius * 2 * s)}
            strokeLinecap="round"
          />
        ) : m.shape.type === "box" ? (
          <polygon
            key={`m${m.id}`}
            points={boxCorners(m.shape)
              .map((q) => `${X(q.x)},${Y(q.y)}`)
              .join(" ")}
            fill="var(--cool)"
            stroke="var(--cool)"
            strokeWidth={0.6}
            strokeLinejoin="round"
          />
        ) : (
          <circle key={`m${m.id}`} cx={X(m.shape.center.x)} cy={Y(m.shape.center.y)} r={Math.max(0.8, m.shape.radius * s)} fill="var(--cool)" />
        ),
      )}
      <circle cx={X(c.goal.x)} cy={Y(c.goal.y) - 2} r={1.6} fill="var(--accent)" />
    </svg>
  );
}

function Item<T extends { id: string; name: string }>(p: {
  item: T;
  open: boolean;
  thumb: React.ReactNode;
  meta?: React.ReactNode;
  /** Show the "open" highlight dimmed (it is current but not what is being shown). */
  dim?: boolean;
  /** A second line under the name (e.g. a robot's training status). */
  sub?: React.ReactNode;
  subTitle?: string;
  onOpen(): void;
  onRename(name: string): void;
  onDuplicate(): void;
  onDelete(): void;
}) {
  const [editing, setEditing] = useState(false);
  return (
    <div className={`lib-item${p.open ? " open" : ""}${p.open && p.dim ? " dim" : ""}`} onClick={() => !editing && p.onOpen()} onDoubleClick={() => setEditing(true)} title={p.item.id}>
      {p.thumb}
      {editing ? (
        <input
          autoFocus
          defaultValue={p.item.name}
          onClick={(e) => e.stopPropagation()}
          onBlur={(e) => {
            setEditing(false);
            if (e.target.value.trim() && e.target.value !== p.item.name) p.onRename(e.target.value);
          }}
          onKeyDown={(e) => {
            e.stopPropagation();
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
            if (e.key === "Escape") setEditing(false);
          }}
        />
      ) : (
        <span className="namecol">
          <span className="name">{p.item.name}</span>
          {p.sub && (
            <span className="sub" title={p.subTitle}>
              {p.sub}
            </span>
          )}
        </span>
      )}
      {!editing && (
        <>
          {p.meta && <span className="meta">{p.meta}</span>}
          <span className="acts" onClick={(e) => e.stopPropagation()}>
            <button className="icon-btn" title="Rename" onClick={() => setEditing(true)}>
              {Icon.rename}
            </button>
            <button className="icon-btn" title="Duplicate" onClick={p.onDuplicate}>
              {Icon.copy}
            </button>
            <button className="icon-btn danger" title="Delete" onClick={p.onDelete}>
              {Icon.trash}
            </button>
          </span>
        </>
      )}
    </div>
  );
}

/**
 * At 1200 px and up the library sits beside the content (expanded or collapsed,
 * remembered). Below that it is a rail with one button that opens the library
 * as a slide-over drawer: it overlays the content, and closes on Escape, on the
 * backdrop, and on picking something. Focus is not trapped.
 */
export function LibraryPanel() {
  const wide = useLayout(selectWide);
  const drawer = useLayout((s) => s.libraryDrawer);
  const open = useApp((s) => s.libraryOpen);
  const ref = useRef<HTMLElement | null>(null);
  const close = () => {
    // Focus goes back to the rail button instead of being lost in a hidden drawer.
    if (ref.current?.contains(document.activeElement)) document.querySelector<HTMLElement>(".library.collapsed button")?.focus();
    useLayout.getState().set({ libraryDrawer: false });
  };

  useEffect(() => {
    if (wide || !drawer) return;
    const k = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("keydown", k);
    // Move focus into the drawer so keyboard users land in it.
    ref.current?.querySelector<HTMLElement>(".lib-head button")?.focus();
    return () => window.removeEventListener("keydown", k);
  }, [wide, drawer]);

  if (wide) {
    if (!open) return <LibraryRail onShow={() => setLibraryOpen(true)} />;
    return <LibraryContent onHide={() => setLibraryOpen(false)} />;
  }
  return (
    <>
      <LibraryRail onShow={() => useLayout.getState().set({ libraryDrawer: !drawer, panelDrawer: false })} expanded={drawer} />
      {drawer && <div className="drawer-backdrop lib-backdrop" onClick={close} />}
      <LibraryContent drawer open={drawer} onHide={close} onPicked={close} innerRef={ref} />
    </>
  );
}

/**
 * "New robot" / "New course". With every starter in the library it makes a
 * blank one straight away; otherwise it opens a menu that also offers the
 * starters that are missing (new in this version of the app, or deleted).
 */
function NewItemButton<T extends { id: string; name: string }>({
  what,
  starters,
  onBlank,
  onStarter,
  picked,
}: {
  what: "robot" | "course";
  starters: T[];
  onBlank(): Promise<unknown> | void;
  onStarter(item: T): Promise<unknown> | void;
  picked(p: Promise<unknown> | void): void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    // Captured, so Escape closes this menu and not the library drawer under it.
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      setOpen(false);
      ref.current?.querySelector("button")?.focus();
    };
    window.addEventListener("pointerdown", down);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", down);
      window.removeEventListener("keydown", key, true);
    };
  }, [open]);

  if (starters.length === 0) {
    return (
      <button className="icon-btn" title={`New ${what}`} onClick={() => picked(onBlank())}>
        {Icon.plus}
      </button>
    );
  }
  const plural = what === "robot" ? "Robots" : "Courses";
  return (
    <span className="more-menu" ref={ref}>
      <button className="icon-btn" title={`New ${what}`} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        {Icon.plus}
      </button>
      {open && (
        <div className={`more-pop floating new-${what}-pop`} role="menu" onClick={() => setOpen(false)}>
          <button className="btn small ghost" role="menuitem" onClick={() => picked(onBlank())}>
            Blank {what}
          </button>
          <span className="label" title={`${plural} that come with Tobor and are not in your library`}>
            Add a starter {what}
          </span>
          {starters.map((r) => (
            <button key={r.id} className="btn small ghost" role="menuitem" onClick={() => picked(onStarter(r))}>
              {r.name}
            </button>
          ))}
        </div>
      )}
    </span>
  );
}

function LibraryRail({ onShow, expanded }: { onShow(): void; expanded?: boolean }) {
  return (
    <aside className="library collapsed">
      <Tip text={expanded ? "Hide library" : "Show library"}>
        <button className="icon-btn" style={{ margin: "10px 6px" }} aria-label="Library" aria-expanded={expanded} onClick={onShow}>
          {Icon.library}
        </button>
      </Tip>
    </aside>
  );
}

function LibraryContent({
  onHide,
  onPicked,
  drawer,
  open = true,
  innerRef,
}: {
  onHide(): void;
  onPicked?(): void;
  drawer?: boolean;
  open?: boolean;
  innerRef?: React.Ref<HTMLElement>;
}) {
  const picked = (p: Promise<unknown> | void) => {
    if (!onPicked) return;
    // Stays open when the pick was cancelled (e.g. "discard unsaved changes?" → no).
    void Promise.resolve(p).then((ok) => ok !== false && onPicked());
  };
  const robots = useApp((s) => s.robots);
  const courses = useApp((s) => s.courses);
  const runs = useTrain((s) => s.runs);
  // Train and Run can show generated terrain instead of the current course:
  // then the course highlight is dimmed, so the list does not claim it.
  const ws = useApp((s) => s.workspace);
  const trainOverride = trainArena.useArena((s) => s.course?.kind === "generated");
  const runOverride = runArena.useArena((s) => s.course?.kind === "generated");
  const courseDimmed = (ws === "train" && trainOverride) || (ws === "run" && runOverride);
  const kind = useApp((s) => s.backendKind);
  const robotId = useRobotEditor((s) => s.history.present.id);
  const courseId = useCourseEditor((s) => s.history.present.id);
  // Nothing is offered until the library has loaded: before that it looks empty.
  const starters = useMemo(() => (kind === "probing" ? [] : missingStarterRobots(robots)), [kind, robots]);
  const courseStarters = useMemo(() => (kind === "probing" ? [] : missingStarterCourses(courses)), [kind, courses]);

  return (
    <aside ref={innerRef} className={`library${drawer ? " drawer" : ""}${drawer && open ? " open" : ""}`} inert={drawer && !open} aria-label="Library">
      <div className="lib-section">
        <div className="lib-head">
          <span className="label">Robots · {robots.length}</span>
          <span>
            <NewItemButton what="robot" starters={starters} onBlank={lib.newRobot} onStarter={lib.addStarterRobot} picked={picked} />
            <button className="icon-btn" title="Hide library" onClick={onHide} style={{ transform: "rotate(180deg)" }}>
              {Icon.chevron}
            </button>
          </span>
        </div>
        <div className="lib-list">
          {robots.map((r) => (
            <Item
              key={r.id}
              item={r}
              open={r.id === robotId}
              thumb={<RobotThumb r={r} />}
              meta={`${r.parts.length}p`}
              sub={trainingShort(robotTraining(r.id, runs))}
              subTitle={trainingText(robotTraining(r.id, runs))}
              onOpen={() => picked(lib.openRobot(r.id))}
              onRename={(n) => void lib.renameRobot(r.id, n)}
              onDuplicate={() => void lib.duplicateRobot(r.id)}
              onDelete={() => void lib.deleteRobot(r.id, r.name)}
            />
          ))}
          {robots.length === 0 && kind !== "probing" && <p className="note" style={{ padding: "0 8px" }}>No robots yet.</p>}
        </div>
      </div>
      <div className="lib-section" style={{ borderTop: "1px solid var(--line)" }}>
        <div className="lib-head">
          <span className="label">Courses · {courses.length}</span>
          <NewItemButton what="course" starters={courseStarters} onBlank={lib.newCourse} onStarter={lib.addStarterCourse} picked={picked} />
        </div>
        <div className="lib-list">
          {courses.map((c) => (
            <Item
              key={c.id}
              item={c}
              open={c.id === courseId}
              dim={courseDimmed}
              thumb={<CourseThumb c={c} />}
              meta={
                c.role === "train" ? (
                  <span className="role-chip train" title="Ticked for practice by default when you start a new training session">
                    practice
                  </span>
                ) : undefined
              }
              onOpen={() => picked(lib.openCourse(c.id))}
              onRename={(n) => void lib.renameCourse(c.id, n)}
              onDuplicate={() => void lib.duplicateCourse(c.id)}
              onDelete={() => void lib.deleteCourse(c.id, c.name)}
            />
          ))}
          {courses.length === 0 && kind !== "probing" && <p className="note" style={{ padding: "0 8px" }}>No courses yet.</p>}
        </div>
      </div>
    </aside>
  );
}
