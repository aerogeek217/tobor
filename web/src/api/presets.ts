// Starter content from ../presets, bundled at build time. Any JSON file added
// to presets/robots or presets/courses is picked up automatically.
import type { CourseSpec, RobotSpec } from "./types";

const robotFiles = import.meta.glob<RobotSpec>("../../../presets/robots/*.json", { eager: true, import: "default" });
const courseFiles = import.meta.glob<CourseSpec>("../../../presets/courses/*.json", { eager: true, import: "default" });

const copy = <T>(x: T): T => JSON.parse(JSON.stringify(x)) as T;

export const presetRobots = (): RobotSpec[] => Object.values(robotFiles).map(copy);
export const presetCourses = (): CourseSpec[] => Object.values(courseFiles).map(copy);
