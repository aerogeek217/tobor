import { beforeEach, describe, expect, it } from "vitest";
import { LocalBackend, type KeyValueStore } from "../api/backend";
import { useApp } from "./appStore";
import { useRobotEditor } from "./robotStore";
import { useCourseEditor } from "./courseStore";
import { isDirty } from "./docStore";
import { answerLeave, deleteInEditor, duplicateInEditor, editCourse, editRobot, editorHasChanges, leaveEditor, newBlankRobot, saveEditor, useLeaveAsk } from "./editor";
import { loadSelections, reconcileWithLibrary, setCourse, setRobot, useSelections } from "./selections";
import { answerAsk, useAsk } from "./ask";
import { setTrainingLink } from "./library";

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

/** Answer the next question of the app's dialog (null: Cancel); records its title. */
const asked: string[] = [];
function answerAskWith(key: string | null): () => void {
  return useAsk.subscribe((s) => {
    if (s.question) {
      asked.push(s.question.title);
      queueMicrotask(() => answerAsk(key));
    }
  });
}

/** What the training side says each robot has, and what was stopped. */
let has: Record<string, { brain: boolean; search: boolean }> = {};
let stopped: string[] = [];

/** Answer the "unsaved changes" question as soon as it is asked. */
function answerWith(a: "save" | "discard" | "stay"): () => void {
  return useLeaveAsk.subscribe((s) => {
    if (s.asking) queueMicrotask(() => answerLeave(a));
  });
}

const rename = (name: string) => useRobotEditor.getState().apply((r) => ({ ...r, name }));

beforeEach(async () => {
  asked.length = 0;
  has = {};
  stopped = [];
  setTrainingLink({
    of: (id) => has[id] ?? { brain: false, search: false },
    stop: async (id) => {
      stopped.push(id);
      return null;
    },
    refresh: async () => undefined,
  });
  (globalThis as { localStorage?: unknown }).localStorage = new MemStore();
  loadSelections();
  useApp.setState({ backend: new LocalBackend(new MemStore()), backendKind: "local", editor: null, toasts: [] });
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
  });

  it("Save stores the new version: the screen sees it", async () => {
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

describe("a robot or course new to the library becomes the choice", () => {
  it("a duplicated robot", async () => {
    setRobot("dog");
    setCourse("ledges");
    await editRobot("dog");
    expect(await duplicateInEditor()).toBe(true);
    const copy = useRobotEditor.getState().history.present;
    expect(copy.id).not.toBe("dog");
    expect(useApp.getState().robots.some((r) => r.id === copy.id)).toBe(true);
    await leaveEditor();
    expect(useSelections.getState().robotId).toBe(copy.id);
    expect(useSelections.getState().courseId).toBe("ledges");
  });

  it("a duplicated course", async () => {
    setCourse("ledges");
    await editCourse("ledges");
    expect(await duplicateInEditor()).toBe(true);
    const copy = useCourseEditor.getState().history.present;
    await leaveEditor();
    expect(useSelections.getState().courseId).toBe(copy.id);
  });

  it("editing an existing robot leaves the choice alone", async () => {
    setRobot("walker");
    await editRobot("dog");
    rename("Dog renamed");
    await saveEditor();
    await leaveEditor();
    expect(useSelections.getState().robotId).toBe("walker");
  });
});

describe("Delete in the editor", () => {
  it("asks, deletes, goes back, and the choice falls back to another robot", async () => {
    setRobot("dog");
    await editRobot("dog");
    let off = answerAskWith(null);
    expect(await deleteInEditor()).toBe(false);
    off();
    expect(useApp.getState().editor).toBe("robot");
    off = answerAskWith("delete");
    expect(await deleteInEditor()).toBe(true);
    off();
    expect(useApp.getState().editor).toBeNull();
    expect(useApp.getState().robots.some((r) => r.id === "dog")).toBe(false);
    reconcileWithLibrary(useApp.getState().robots, useApp.getState().courses);
    expect(useSelections.getState().robotId).not.toBe("dog");
    expect(useSelections.getState().robotId).not.toBeNull();
  });
});

describe("deleting a robot that has a brain and a search", () => {
  it("says so, stops them first and deletes the robot", async () => {
    has = { dog: { brain: true, search: true } };
    await editRobot("dog");
    let lines: string[] = [];
    const offLines = useAsk.subscribe((q) => q.question && (lines = q.question.lines ?? []));
    const off = answerAskWith("delete");
    expect(await deleteInEditor()).toBe(true);
    off();
    offLines();
    expect(lines.join(" ")).toContain("its brain and its body search");
    expect(stopped).toEqual(["dog"]);
    expect(useApp.getState().robots.some((r) => r.id === "dog")).toBe(false);
  });
});

describe("saving a changed body of a robot that has a brain", () => {
  const moveCore = () =>
    useRobotEditor.getState().apply((r) => ({ ...r, parts: r.parts.map((p, i) => (i === 0 ? { ...p, density: p.density * 1.5 } : p)) }));

  it("a new name alone saves without asking", async () => {
    has = { dog: { brain: true, search: false } };
    await editRobot("dog");
    rename("Dog renamed");
    expect(await saveEditor()).toBe(true);
    expect(asked).toEqual([]);
    expect(useApp.getState().robots.find((r) => r.id === "dog")?.name).toBe("Dog renamed");
  });

  it("without a brain or a search, a changed body saves without asking", async () => {
    await editRobot("dog");
    moveCore();
    expect(await saveEditor()).toBe(true);
    expect(asked).toEqual([]);
  });

  it("cancel: nothing is saved", async () => {
    has = { dog: { brain: true, search: false } };
    await editRobot("dog");
    const before = JSON.stringify(useApp.getState().robots.find((r) => r.id === "dog"));
    moveCore();
    const off = answerAskWith(null);
    expect(await saveEditor()).toBe(false);
    off();
    expect(asked.length).toBe(1);
    expect(JSON.stringify(useApp.getState().robots.find((r) => r.id === "dog"))).toBe(before);
    expect(editorHasChanges()).toBe(true);
  });

  it("Save as a new robot: the robot stays as it was, the changed body is a new robot, chosen on the way out", async () => {
    has = { dog: { brain: true, search: true } };
    setRobot("dog");
    await editRobot("dog");
    const before = JSON.stringify(useApp.getState().robots.find((r) => r.id === "dog"));
    const name = useRobotEditor.getState().history.present.name;
    moveCore();
    const off = answerAskWith("new");
    expect(await saveEditor()).toBe(true);
    off();
    const copy = useRobotEditor.getState().history.present;
    expect(copy.id).not.toBe("dog");
    expect(copy.name).toBe(`${name} 2`);
    expect(editorHasChanges()).toBe(false);
    expect(JSON.stringify(useApp.getState().robots.find((r) => r.id === "dog"))).toBe(before);
    expect(useApp.getState().robots.some((r) => r.id === copy.id)).toBe(true);
    expect(stopped).toEqual([]);
    await leaveEditor();
    expect(useSelections.getState().robotId).toBe(copy.id);
  });

  it("Save and reset: stops what trains, then saves here", async () => {
    has = { dog: { brain: true, search: false } };
    await editRobot("dog");
    moveCore();
    const off = answerAskWith("reset");
    expect(await saveEditor()).toBe(true);
    off();
    expect(stopped).toEqual(["dog"]);
    expect(useRobotEditor.getState().history.present.id).toBe("dog");
    expect(editorHasChanges()).toBe(false);
  });
});
