// The settings dialog's saved courses: one row per course, each with a
// three-way choice (Training, Test, Neither) in three radio columns.
import type { CourseSpec } from "../../api/types";
import { CourseThumb } from "../../components/thumbs";
import { courseRole, roleCounts, type ConfigForm, type CourseRole } from "./configForm";

const ROLES: Array<{ role: CourseRole; label: string }> = [
  { role: "training", label: "Training" },
  { role: "test", label: "Test" },
  { role: "neither", label: "Neither" },
];

export function CourseRoles({ courses, form, onRole }: { courses: readonly CourseSpec[]; form: Pick<ConfigForm, "practiceCourses" | "testCourses">; onRole(id: string, role: CourseRole): void }) {
  if (courses.length === 0) return <p className="note">No saved courses.</p>;
  const counts = roleCounts(form, courses);
  return (
    <div className="role-table">
      <div className="role-head" aria-hidden="true">
        <span />
        {ROLES.map((r) => (
          <span key={r.role} className={`role-col ${r.role}`}>
            {r.label}
            <b className="mono">{counts[r.role]}</b>
          </span>
        ))}
      </div>
      {courses.map((c) => {
        const now = courseRole(form, c.id);
        return (
          <div key={c.id} className={`role-row ${now}`} role="radiogroup" aria-label={c.name}>
            <span className="role-course">
              <CourseThumb course={c} width={84} height={26} />
              <span className="role-name">{c.name}</span>
            </span>
            {ROLES.map((r) => (
              <label key={r.role} className={`role-cell ${r.role}${now === r.role ? " on" : ""}`}>
                <input type="radio" name={`role-${c.id}`} value={r.role} checked={now === r.role} onChange={() => onRole(c.id, r.role)} aria-label={r.label} />
                <span className="role-dot" aria-hidden="true" />
              </label>
            ))}
          </div>
        );
      })}
    </div>
  );
}
