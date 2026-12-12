import { describe, expect, it } from "vitest";
import type { RunSummary } from "../../api/types";
import { defaultBrain, robotTraining, trainingShort, trainingText } from "./robotStatus";

const run = (p: Partial<RunSummary>): RunSummary => ({
  id: "x",
  robot_id: "rover",
  robot_name: "Rover",
  status: "stopped",
  generation: 120,
  created_at: 1,
  elapsed_secs: 60,
  difficulty: 1,
  last_checkpoint: 120,
  validation_completion: 0.84,
  test_completion: null,
  champion_completion: 1,
  robot_current: true,
  tunes_body: false,
  search: null,
  benchmark: null,
  settings_changes: 0,
  learner: "reinforcement",
  ...p,
});

describe("robot training status", () => {
  it("is untrained without sessions", () => {
    expect(robotTraining("rover", [])).toEqual({ kind: "untrained" });
    expect(trainingText(robotTraining("rover", [run({ robot_id: "dog" })]))).toBe("Untrained");
  });

  it("uses the most recent session for the current body, a training one winning", () => {
    const old = run({ id: "old", created_at: 1 });
    const newer = run({ id: "new", created_at: 5, generation: 40 });
    const training = run({ id: "live", created_at: 3, status: "running", generation: 12 });
    expect(defaultBrain("rover", [old, newer])!.id).toBe("new");
    expect(defaultBrain("rover", [old, newer, training])!.id).toBe("live");
    expect(trainingText(robotTraining("rover", [old, training]))).toBe("Training now · brain 12");
    expect(trainingText(robotTraining("rover", [old]))).toBe("Trained · 120 generations · reaches the goal in 84% of tries on new terrain");
    expect(trainingShort(robotTraining("rover", [old]))).toBe("trained · 84% new terrain");
  });

  it("says when every session is for an earlier version of the body, and reads old data as current", () => {
    const stale = run({ robot_current: false });
    expect(robotTraining("rover", [stale]).kind).toBe("stale");
    expect(defaultBrain("rover", [stale])).toBeNull();
    expect(trainingText(robotTraining("rover", [stale]))).toBe("Trained on an earlier version of this body");
    const legacy = run({}) as Partial<RunSummary>;
    delete legacy.robot_current;
    expect(robotTraining("rover", [legacy as RunSummary]).kind).toBe("trained");
  });
});
