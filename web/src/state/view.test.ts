import { beforeEach, describe, expect, it, vi } from "vitest";

function memoryStorage(): Storage {
  const m = new Map<string, string>();
  return {
    get length() {
      return m.size;
    },
    clear: () => m.clear(),
    getItem: (k) => (m.has(k) ? m.get(k)! : null),
    key: (i) => [...m.keys()][i] ?? null,
    removeItem: (k) => void m.delete(k),
    setItem: (k, v) => void m.set(k, String(v)),
  };
}

beforeEach(() => {
  (globalThis as { localStorage?: Storage }).localStorage = memoryStorage();
  vi.resetModules();
});

describe("the Play | Lab switch", () => {
  it("starts on Play", async () => {
    const { useView } = await import("./view");
    expect(useView.getState().view).toBe("play");
  });

  it("is remembered between visits", async () => {
    const a = await import("./view");
    a.setView("lab");
    expect(a.useView.getState().view).toBe("lab");
    expect(localStorage.getItem(a.VIEW_KEY)).toBe("lab");
    vi.resetModules();
    const b = await import("./view");
    expect(b.useView.getState().view).toBe("lab");
    b.setView("play");
    vi.resetModules();
    expect((await import("./view")).useView.getState().view).toBe("play");
  });

  it("reads anything else as Play", async () => {
    localStorage.setItem("tobor.view", "garbage");
    expect((await import("./view")).readView()).toBe("play");
  });
});

describe("the Body search switch", () => {
  it("starts on", async () => {
    const { useEvolve } = await import("./view");
    expect(useEvolve.getState().on).toBe(true);
  });

  it("is remembered between visits", async () => {
    const a = await import("./view");
    a.useEvolve.getState().setOn(false);
    expect(a.useEvolve.getState().on).toBe(false);
    expect(localStorage.getItem(a.EVOLVE_KEY)).toBe("off");
    vi.resetModules();
    const b = await import("./view");
    expect(b.useEvolve.getState().on).toBe(false);
    b.useEvolve.getState().setOn(true);
    vi.resetModules();
    expect((await import("./view")).useEvolve.getState().on).toBe(true);
  });

  it("reads anything but off as on", async () => {
    localStorage.setItem("tobor.bodySearch", "garbage");
    expect((await import("./view")).readEvolve()).toBe(true);
  });
});

describe("Play's Details palette", () => {
  it("starts closed", async () => {
    const { useDetails } = await import("./view");
    expect(useDetails.getState().open).toBe(false);
  });

  it("is remembered between visits", async () => {
    const a = await import("./view");
    a.useDetails.getState().setOpen(true);
    expect(localStorage.getItem(a.DETAILS_KEY)).toBe("open");
    vi.resetModules();
    const b = await import("./view");
    expect(b.useDetails.getState().open).toBe(true);
    b.useDetails.getState().setOpen(false);
    expect(localStorage.getItem(b.DETAILS_KEY)).toBe("closed");
    vi.resetModules();
    expect((await import("./view")).useDetails.getState().open).toBe(false);
  });

  it("reads anything but open as closed", async () => {
    localStorage.setItem("tobor.playDetails", "garbage");
    expect((await import("./view")).readDetails()).toBe(false);
  });
});

describe("open Lab panels", () => {
  it("are remembered by id; others use their default", async () => {
    const a = await import("./view");
    expect(a.panelOpen(a.usePanels.getState().open, "train.eval", true)).toBe(true);
    a.usePanels.getState().setOpen("train.eval", false);
    vi.resetModules();
    const b = await import("./view");
    const open = b.usePanels.getState().open;
    expect(b.panelOpen(open, "train.eval", true)).toBe(false);
    expect(b.panelOpen(open, "train.bins", false)).toBe(false);
    expect(b.panelOpen(open, undefined, true)).toBe(true);
  });

  it("ignore a broken stored value", async () => {
    localStorage.setItem("tobor.panels", "{not json");
    expect((await import("./view")).usePanels.getState().open).toEqual({});
    vi.resetModules();
    localStorage.setItem("tobor.panels", JSON.stringify({ a: true, b: "yes" }));
    expect((await import("./view")).usePanels.getState().open).toEqual({ a: true });
  });
});

describe("heights set by dragging a divider", () => {
  it("are remembered by id, and forgotten on request", async () => {
    const a = await import("./view");
    expect(a.useSizes.getState().sizes["search.tree"]).toBeUndefined();
    a.useSizes.getState().setSize("search.tree", 180.4);
    vi.resetModules();
    const b = await import("./view");
    expect(b.useSizes.getState().sizes).toEqual({ "search.tree": 180 });
    b.useSizes.getState().setSize("search.tree", null);
    vi.resetModules();
    expect((await import("./view")).useSizes.getState().sizes).toEqual({});
  });

  it("ignore a broken stored value", async () => {
    localStorage.setItem("tobor.sizes", "[1, 2]");
    expect((await import("./view")).useSizes.getState().sizes).toEqual({});
    vi.resetModules();
    localStorage.setItem("tobor.sizes", JSON.stringify({ a: 200, b: "tall", c: -4 }));
    expect((await import("./view")).useSizes.getState().sizes).toEqual({ a: 200 });
  });
});
