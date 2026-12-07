// Starter content from ../presets, bundled at build time. Any JSON file added
// to presets/robots or presets/courses is picked up automatically.
import type { CourseSpec, RobotSpec } from "./types";

const robotFiles = import.meta.glob<RobotSpec>("../../../presets/robots/*.json", { eager: true, import: "default" });
const courseFiles = import.meta.glob<CourseSpec>("../../../presets/courses/*.json", { eager: true, import: "default" });

const copy = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;

export const presetRobots = (): RobotSpec[] => Object.values(robotFiles).map(copy);
export const presetCourses = (): CourseSpec[] => Object.values(courseFiles).map(copy);

/**
 * Starter robots that are not in the library, by name. A library is only
 * seeded when it is first created, so a starter added in a later version of
 * the app (or one that was deleted) is offered here instead.
 */
export function missingStarterRobots(library: readonly { id: string }[]): RobotSpec[] {
  const have = new Set(library.map((r) => r.id));
  return presetRobots()
    .filter((r) => !have.has(r.id))
    .sort((a, b) => a.name.localeCompare(b.name));
}
