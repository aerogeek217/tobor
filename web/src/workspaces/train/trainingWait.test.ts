import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RunSummary } from "../../api/types";
import { beginWait, endWait, setTrainingError, useTrainingWait } from "./trainingWait";
import { trainStore } from "./trainStore";
import { NO_ANSWER, WAIT_LIMIT_MS } from "./trainingGroupModel";

/** A brain of robot "r1" as the lists hold it. */
const brain = (status: RunSummary["status"]) => ({ id: "b1", robot_id: "r1", robot_name: "Rover", status, generation: 10, last_checkpoint: 10, created_at: 1, search: null }) as unknown as RunSummary;

describe("the robot's wait for the server", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    useTrainingWait.setState({ waits: {}, errors: {} });
    trainStore.getState().set({ runs: [brain("running")] });
  });
  afterEach(() => {
    endWait("r1");
    vi.useRealTimers();
  });

  it("begins at once and clears the robot's error", () => {
    setTrainingError("r1", "Not connected to the server.");
    beginWait("r1", "pause");
    expect(useTrainingWait.getState().waits.r1?.kind).toBe("pause");
    expect(useTrainingWait.getState().errors.r1).toBeUndefined();
  });

  it("ends a pause when the training is saved and unloaded", () => {
    beginWait("r1", "pause");
    trainStore.getState().set({ runs: [brain("stopped")] });
    expect(useTrainingWait.getState().waits.r1).toBeUndefined();
    expect(useTrainingWait.getState().errors.r1).toBeUndefined();
  });

  it("says there was no answer after 30 s", () => {
    beginWait("r1", "pause");
    vi.advanceTimersByTime(WAIT_LIMIT_MS - 1);
    expect(useTrainingWait.getState().waits.r1).toBeDefined();
    vi.advanceTimersByTime(1);
    expect(useTrainingWait.getState().waits.r1).toBeUndefined();
    expect(useTrainingWait.getState().errors.r1).toBe(NO_ANSWER);
  });

  it("keeps an error it ends with, for every view", () => {
    beginWait("r1", "start");
    endWait("r1", "Not connected to the server.");
    expect(useTrainingWait.getState().errors.r1).toBe("Not connected to the server.");
  });
});
