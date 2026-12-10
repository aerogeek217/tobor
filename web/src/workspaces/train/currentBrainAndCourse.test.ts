import { describe, expect, it } from "vitest";
import type { RunSummary } from "../../api/types";
import { courseChoiceFor } from "./currentCourse";
import { pickBrainFor } from "./robotStatus";

const run = (p: Partial<RunSummary>): RunSummary => ({
  id: "x",
  robot_id: "rover",
  robot_name: "Rover",
  status: "stopped",
  generation: 10,
  created_at: 1,
  elapsed_secs: 1,
  difficulty: 0,
  last_checkpoint: 10,
  validation_completion: 0.5,
  test_completion: null,
  champion_completion: 1,
  robot_current: true,
  tunes_body: false,
  search: null,
  benchmark: null,
  learner: "evolution",
  ...p,
});

describe("Train shows the current robot's brain", () => {
  it("picks its training brain, else its newest for the current body, else its newest", () => {
    const old = run({ id: "old", created_at: 1 });
    const newer = run({ id: "newer", created_at: 5 });
    const earlier = run({ id: "earlierBody", created_at: 9, robot_current: false });
    const training = run({ id: "training", created_at: 3, status: "running" });
    const dog = run({ id: "dog", robot_id: "dog", created_at: 99, status: "running" });
    expect(pickBrainFor("rover", [old, newer, earlier, dog])!.id).toBe("newer");
    expect(pickBrainFor("rover", [old, newer, earlier, training])!.id).toBe("training");
    expect(pickBrainFor("rover", [earlier])!.id).toBe("earlierBody");
    // Another robot's brain is never shown for this one.
    expect(pickBrainFor("rover", [dog])).toBeNull();
    expect(pickBrainFor("dog", [old, dog])!.id).toBe("dog");
  });
});

describe("the arenas follow the current course", () => {
  it("by id when it is saved and unchanged, inline with its unsaved edits otherwise", () => {
    expect(courseChoiceFor("ledges", ["flat-run", "ledges"], false)).toEqual({ kind: "library", id: "ledges" });
    expect(courseChoiceFor("ledges", ["flat-run", "ledges"], true)).toEqual({ kind: "editing" });
    expect(courseChoiceFor("course-new", ["flat-run"], false)).toEqual({ kind: "editing" });
  });
});
