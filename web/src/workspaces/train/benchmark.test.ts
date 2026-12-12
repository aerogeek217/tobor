import { describe, expect, it } from "vitest";
import type { RunDetail, RunSummary } from "../../api/types";
import { BackendError, type Backend } from "../../api/backend";
import { WsClient, type SocketLike } from "../../api/wsClient";
import { presetRobots } from "../../api/presets";
import { ioLayout } from "../../model/layout";
import { FALLBACK_TRAIN_DEFAULTS, fromForm, toForm } from "./configForm";
import { benchmarkText } from "./robotStatus";
import { connectTrainSync, createTrainStore } from "./trainStore";

describe("the standard test as a number", () => {
  it("is courses out of 32 with one decimal, or nothing when not measured", () => {
    expect(benchmarkText(17 / 32)).toBe("17.0 of 32");
    expect(benchmarkText(0.5781)).toBe("18.5 of 32");
    expect(benchmarkText(0)).toBe("0.0 of 32");
    expect(benchmarkText(1)).toBe("32.0 of 32");
    expect(benchmarkText(null)).toBeNull();
    expect(benchmarkText(undefined)).toBeNull();
    expect(benchmarkText(Number.NaN)).toBeNull();
  });

  it("a new session always asks for the fixed test courses", () => {
    expect(FALLBACK_TRAIN_DEFAULTS.fixed_test_courses).toBe(true);
    const old = { ...FALLBACK_TRAIN_DEFAULTS, fixed_test_courses: false };
    expect(fromForm(toForm(old), old).fixed_test_courses).toBe(true);
  });
});

class FakeSocket implements SocketLike {
  binaryType = "blob";
  readyState = 1;
  onopen: SocketLike["onopen"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  onmessage: SocketLike["onmessage"] = null;
  send() {}
  close() {}
}

const rover = presetRobots().find((r) => r.id === "rover")!;
const summary = (p: Partial<RunSummary> = {}): RunSummary => ({
  id: "r1",
  robot_id: "rover",
  robot_name: "Rover",
  status: "stopped",
  generation: 40,
  created_at: 1,
  elapsed_secs: 10,
  difficulty: 0.2,
  last_checkpoint: 40,
  validation_completion: 0.5,
  test_completion: null,
  champion_completion: null,
  robot_current: true,
  tunes_body: false,
  learner: "evolution",
  search: null,
  benchmark: null,
  settings_changes: 0,
  ...p,
});

describe("measuring a brain on the standard test", () => {
  function setup(answer: () => Promise<RunSummary>) {
    const sock = new FakeSocket();
    const ws = new WsClient({ factory: () => sock });
    ws.connect();
    sock.onopen?.({});
    const calls: string[] = [];
    const detail: RunDetail = { summary: summary(), config: FALLBACK_TRAIN_DEFAULTS, robot: rover, body: null, layout: ioLayout(rover), gens: [], evals: [], checkpoints: [0, 40], config_changes: [] };
    const backend = {
      kind: "server",
      listRuns: async () => [summary(), summary({ id: "r2" })],
      getRun: async () => detail,
      benchmarkRun: (id: string) => {
        calls.push(id);
        return answer();
      },
    } as unknown as Backend;
    const store = createTrainStore();
    const sync = connectTrainSync(store, ws, () => backend);
    return { store, sync, calls };
  }

  it("puts the result in the list and in the brain shown", async () => {
    const t = setup(async () => summary({ benchmark: 0.53125 }));
    await t.sync.refreshRuns();
    t.sync.select("r1");
    await t.sync.loadRun("r1");
    expect(await t.sync.measureBenchmark("r1")).toBeNull();
    expect(t.calls).toEqual(["r1"]);
    expect(t.store.getState().runs.find((r) => r.id === "r1")?.benchmark).toBe(0.53125);
    expect(t.store.getState().runs.find((r) => r.id === "r2")?.benchmark).toBeNull();
    expect(t.store.getState().run?.detail.summary.benchmark).toBe(0.53125);
  });

  it("returns the server's refusal and changes nothing", async () => {
    const t = setup(() => Promise.reject(new BackendError("Run r1 is training", 409)));
    await t.sync.refreshRuns();
    expect(await t.sync.measureBenchmark("r1")).toBe("Run r1 is training");
    expect(t.store.getState().runs.find((r) => r.id === "r1")?.benchmark).toBeNull();
  });
});
