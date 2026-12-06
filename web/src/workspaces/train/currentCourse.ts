// The current course (the one open in Courses, highlighted in the library) as
// the arenas use it: by id when it is saved and unchanged, otherwise sent
// inline with its unsaved edits.
import { useApp } from "../../state/appStore";
import { useCourseEditor } from "../../state/courseStore";
import { isDirty } from "../../state/docStore";
import type { CourseChoice } from "./arenaStore";

export function courseChoiceFor(courseId: string, savedIds: readonly string[], dirty: boolean): CourseChoice {
  return savedIds.includes(courseId) && !dirty ? { kind: "library", id: courseId } : { kind: "editing" };
}

export function currentCourseChoice(): CourseChoice {
  const ed = useCourseEditor.getState();
  return courseChoiceFor(
    ed.history.present.id,
    useApp.getState().courses.map((c) => c.id),
    isDirty(ed),
  );
}

/** React hook: the current course as a choice, plus a stable key that changes when it does. */
export function useCurrentCourse(): { choice: CourseChoice; key: string; name: string; unsaved: boolean } {
  const id = useCourseEditor((s) => s.history.present.id);
  const name = useCourseEditor((s) => s.history.present.name);
  const dirty = useCourseEditor(isDirty);
  const saved = useApp((s) => s.courses.some((c) => c.id === id));
  const choice = courseChoiceFor(id, saved ? [id] : [], dirty);
  return { choice, key: `${choice.kind}:${id}`, name, unsaved: choice.kind === "editing" };
}
