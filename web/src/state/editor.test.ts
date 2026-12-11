import { beforeEach, describe, expect, it } from "vitest";
import { LocalBackend, type KeyValueStore } from "../api/backend";
import { useApp } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty } from "./docStore";
import { answerLeave, deleteInEditor, duplicateInEditor, editCourse, editRobot, editorHasChanges, leaveEditor, newBlankRobot, saveEditor, useLeaveAsk } from "./editor";
import { loadSelections, reconcileWithLibrary, setRaceRobot, setTrainRobot, useSelections } from "./selections";

class MemStore implements KeyValueStore {
  m = new Map<string, string>();
  getItem(k: string) {
    return this.m.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.m.set(k, v);
  }
  removeItem(k: string) {
    this.m.delete(k);
  }
}

let confirmAnswer = true;
(globalThis as { window?: unknown }).window = { confirm: () => confirmAnswer };

/** Answer the "unsaved changes" question as soon as it is asked. */
function answerWith(a: "save" | "discard" | "stay"): () => void {
  return useLeaveAsk.subscribe((s) => {
    if (s.asking) queueMicrotask(() => answerLeave(a));
  });
}

const rename = (name: string) => useRobotEditor.getState().apply((r) => ({ ...r, name }));

beforeEach(async () => {
  confirmAnswer = true;
  (globalThis as { localStorage?: unknown }).localStorage = new MemStore();
  loadSelections();
  useApp.setState({ backend: new LocalBackend(new MemStore()), backendKind: "local", editor: null, workspace: "train", toasts: [] });
  await useApp.getState().refreshLibrary();
  reconcileWithLibrary(useApp.getState().robots, useApp.getState().courses);
});

describe("the editors open from a picker and go back", () => {
  it("the pencil opens a saved robot, unchanged; Back closes it without asking", async () => {
    expect(await editRobot("dog")).toBe(true);
    expect(useApp.getState().editor).toBe("robot");
    expect(useRobotEditor.getState().history.present.id).toBe("dog");
    expect(isDirty(useRobotEditor.getState())).toBe(false);
    expect(await leaveEditor()).toBe(true);
    expect(useApp.getState().editor).toBeNull();
    expect(useApp.getState().workspace).toBe("train");
  });

  it("Save stores the new version: the tabs see it", async () => {
    await editRobot("dog");
    rename("Dog two");
    expect(editorHasChanges()).toBe(true);
    expect(await saveEditor()).toBe(true);
    expect(useApp.getState().robots.find((r) => r.id === "dog")?.name).toBe("Dog two");
    expect(editorHasChanges()).toBe(false);
    expect(await leaveEditor()).toBe(true);
  });

  it("opens a course the same way", async () => {
    expect(await editCourse("ledges")).toBe(true);
    expect(useApp.getState().editor).toBe("course");
    expect(useCourseEditor.getState().history.present.id).toBe("ledges");
    expect(await leaveEditor()).toBe(true);
  });
});

describe("leaving with unsaved changes asks first", () => {
  it("stay: the editor stays open with the changes", async () => {
    await editRobot("dog");
    rename("Dog edited");
    const off = answerWith("stay");
    expect(await leaveEditor()).toBe(false);
    off();
    expect(useApp.getState().editor).toBe("robot");
    expect(useRobotEditor.getState().history.present.name).toBe("Dog edited");
  });

  it("discard: the editor closes and the library keeps the saved version", async () => {
    await editRobot("dog");
    const before = useApp.getState().robots.find((r) => r.id === "dog")!.name;
    rename("Dog edited");
    const off = answerWith("discard");
    expect(await leaveEditor()).toBe(true);
    off();
    expect(useApp.getState().editor).toBeNull();
    expect(useApp.getState().robots.find((r) => r.id === "dog")!.name).toBe(before);
  });

  it("save: the changes are saved, then the editor closes", async () => {
    await editRobot("dog");
    rename("Dog saved on the way out");
    const off = answerWith("save");
    expect(await leaveEditor()).toBe(true);
    off();
    expect(useApp.getState().editor).toBeNull();
    expect(useApp.getState().robots.find((r) => r.id === "dog")!.name).toBe("Dog saved on the way out");
  });

  it("a new, untouched robot has nothing to lose", async () => {
    newBlankRobot();
    expect(editorHasChanges()).toBe(false);
    expect(await leaveEditor()).toBe(true);
  });
});

describe("a robot new to the library becomes the tab's choice", () => {
  it("in the tab the editor was opened from only", async () => {
    setTrainRobot("dog");
    setRaceRobot("walker");
    useApp.getState().setWorkspace("race");
    await editRobot("dog");
    expect(await duplicateInEditor()).toBe(true);
    const copy = useRobotEditor.getState().history.present;
    expect(copy.id).not.toBe("dog");
    expect(useApp.getState().robots.some((r) => r.id === copy.id)).toBe(true);
    await leaveEditor();
    expect(useSelections.getState().race.robotId).toBe(copy.id);
    expect(useSelections.getState().train.robotId).toBe("dog");
  });

  it("editing an existing robot leaves the choice alone", async () => {
    setTrainRobot("walker");
    await editRobot("dog");
    rename("Dog renamed");
    await saveEditor();
    await leaveEditor();
    expect(useSelections.getState().train.robotId).toBe("walker");
  });
});

describe("Delete in the editor", () => {
  it("asks, deletes, goes back, and the tab falls back to another robot", async () => {
    setTrainRobot("dog");
    await editRobot("dog");
    confirmAnswer = false;
    expect(await deleteInEditor()).toBe(false);
    expect(useApp.getState().editor).toBe("robot");
    confirmAnswer = true;
    expect(await deleteInEditor()).toBe(true);
    expect(useApp.getState().editor).toBeNull();
    expect(useApp.getState().robots.some((r) => r.id === "dog")).toBe(false);
    reconcileWithLibrary(useApp.getState().robots, useApp.getState().courses);
    expect(useSelections.getState().train.robotId).not.toBe("dog");
    expect(useSelections.getState().train.robotId).not.toBeNull();
  });
});
