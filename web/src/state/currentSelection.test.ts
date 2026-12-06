import { beforeEach, describe, expect, it } from "vitest";
import { LocalBackend, type KeyValueStore } from "../api/backend";
import { useApp } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { openCourse, openRobot } from "./library";

class MemStore implements KeyValueStore {
  m = new Map<string, string>();
  getItem(k: string) {
    return this.m.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.m.set(k, v);
  }
}

let answer = true;
(globalThis as { window?: unknown }).window = { confirm: () => answer };

describe("one current robot and course for the whole app", () => {
  beforeEach(async () => {
    answer = true;
    useApp.setState({ backend: new LocalBackend(new MemStore()), workspace: "build" });
    await openRobot("rover", { stay: true });
    await openCourse("flat-run", { stay: true });
  });

  it("picking a robot in Train or Run makes it current and stays on that tab", async () => {
    useApp.setState({ workspace: "train" });
    expect(await openRobot("dog")).toBe(true);
    expect(useRobotEditor.getState().history.present.id).toBe("dog");
    expect(useApp.getState().workspace).toBe("train");
    useApp.setState({ workspace: "run" });
    expect(await openCourse("ledges")).toBe(true);
    expect(useCourseEditor.getState().history.present.id).toBe("ledges");
    expect(useApp.getState().workspace).toBe("run");
  });

  it("picking from Robots or Courses opens the editor tab, as before", async () => {
    useApp.setState({ workspace: "course" });
    await openRobot("biped");
    expect(useApp.getState().workspace).toBe("build");
  });

  it("asks before discarding unsaved edits, and keeps them when declined", async () => {
    useApp.setState({ workspace: "train" });
    useRobotEditor.getState().apply((r) => ({ ...r, name: "Rover edited" }));
    answer = false;
    expect(await openRobot("dog")).toBe(false);
    expect(useRobotEditor.getState().history.present.name).toBe("Rover edited");
  });
});
