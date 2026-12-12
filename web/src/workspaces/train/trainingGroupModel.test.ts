import { describe, expect, it } from "vitest";
import { readRoundsLimit, trainingGroup, type GroupInput, type TrainingGroup } from "./trainingGroupModel";
import { roundsTextFor } from "./roundsLimit";

const TIPS = { train: "Continue training this brain from where it stopped", pause: "Pause training", stop: "Stop training" };

const input = (p: Partial<GroupInput> = {}): GroupInput => ({
  status: "stopped",
  hasBrain: true,
  generation: 1542,
  search: null,
  step: null,
  other: null,
  ready: true,
  busy: false,
  canTrain: true,
  asksSettings: false,
  tips: TIPS,
  rounds: { value: null, bad: false },
  error: null,
  ...p,
});

const search = (p: Partial<{ status: "running" | "paused" | "stopped"; round: number; stop_at_round: number | null }> = {}) => ({ status: "running" as const, round: 10, stop_at_round: null, ...p });

const other = { robotId: "rover", robotName: "Rover", status: "running" as const, generation: 300, search: null };

/** The kinds of the group's elements, in the order they are shown. */
const order = (p: Partial<GroupInput>) => trainingGroup(input(p)).parts.map((x) => x.kind);
const labels = (g: TrainingGroup) => g.parts.flatMap((x) => (x.kind === "main" || x.kind === "stop" ? [x.button.label] : []));

describe("the top row's training group", () => {
  it("offers Train for a robot without a brain, and says nothing about not training", () => {
    const g = trainingGroup(input({ hasBrain: false, generation: null }));
    expect(g.state).toBeNull();
    expect(g.stop).toBeNull();
    expect(g.main).toMatchObject({ action: "train", label: "Train", primary: true, disabled: false });
    expect(order({ hasBrain: false, generation: null })).toEqual(["main"]);
  });

  it("offers Train, not Train more, for a robot with a brain", () => {
    const g = trainingGroup(input());
    expect(g.state).toBeNull();
    expect(g.main).toMatchObject({ action: "train", label: "Train", tip: TIPS.train, primary: true });
  });

  it("says the brain while it trains: Pause in the main button's place, then Stop, both quiet", () => {
    const g = trainingGroup(input({ status: "running" }));
    expect(g.state).toMatchObject({ text: "Training · brain 1542", short: "brain 1542", led: "live" });
    expect(g.main).toMatchObject({ action: "pause", label: "Pause", primary: false, tip: TIPS.pause });
    expect(g.stop).toMatchObject({ action: "stop", label: "Stop", primary: false });
    expect(order({ status: "running" })).toEqual(["main", "stop", "state"]);
  });

  it("says paused with Train again in the main button's place, then Stop", () => {
    const g = trainingGroup(input({ status: "paused" }));
    expect(g.state).toMatchObject({ text: "Paused · brain 1542", short: "Paused", led: "paused" });
    expect(g.main).toMatchObject({ action: "resume", label: "Train", primary: true });
    expect(g.main.tip).toBe("Carry on training where it left off");
    expect(order({ status: "paused" })).toEqual(["main", "stop", "state"]);
  });

  it("puts the main button first in every state, with Stop, the state, another robot and an error after it in that order", () => {
    const error = "Not connected to the server.";
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const busy of [false, true]) {
        for (const o of [null, other]) {
          const kinds = order({ status, busy, other: o, error });
          expect(kinds[0]).toBe("main");
          const expected = [status === "stopped" ? [] : ["stop", "state"], o ? ["other"] : [], ["error"]].flat();
          expect(kinds.slice(1)).toEqual(expected);
        }
      }
    }
  });

  it("never says Train more or Resume", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const hasBrain of [false, true]) {
        for (const s of [null, search({ status: status === "stopped" ? "stopped" : status })]) {
          const g = trainingGroup(input({ status, hasBrain, search: s, ready: hasBrain }));
          const words = [...labels(g), g.main.tip, g.stop?.tip ?? "", g.state?.tip ?? ""].join(" ");
          expect(words).not.toMatch(/Train more|Resume/);
          expect(labels(g)).not.toContain("Train more");
          expect(labels(g)).not.toContain("Resume");
        }
      }
    }
  });

  it("says a body search's round and which body of how many trains", () => {
    const g = trainingGroup(input({ status: "running", search: search(), step: { kind: "body", at: 4, of: 6 } }));
    expect(g.state?.text).toBe("round 11 · body 4 of 6");
    expect(g.state?.short).toBe("round 11");
  });

  it("says when a body search compares its bodies, and its round limit", () => {
    const g = trainingGroup(input({ status: "running", search: search({ stop_at_round: 20 }), step: { kind: "comparing" } }));
    expect(g.state?.text).toBe("round 11 of 20 · comparing");
  });

  it("says only the round while it is not known which body trains", () => {
    expect(trainingGroup(input({ status: "running", search: search(), step: null })).state?.text).toBe("round 11");
  });

  it("says a paused body search", () => {
    const g = trainingGroup(input({ status: "paused", search: search({ status: "paused" }) }));
    expect(g.state).toMatchObject({ text: "Paused · round 11", short: "Paused", led: "paused" });
    // What is paused is the whole evolution (the brains' training too), not only the body search.
    expect(g.state?.tip).toBe("Evolution is paused at round 11. Train carries on exactly where it was.");
    expect(g.main).toMatchObject({ label: "Train", tip: "Carry on with the evolution exactly where it was" });
  });

  it("names another robot that trains after this one's Train", () => {
    const g = trainingGroup(input({ other }));
    expect(g.other).toMatchObject({ robotId: "rover", text: "Rover · training, brain 300", short: "Rover", led: "live" });
    expect(g.other?.tip).toMatch(/Click to watch it/);
    expect(labels(g)).toEqual(["Train"]);
    expect(order({ other })).toEqual(["main", "other"]);
  });

  it("names another robot's body search, paused", () => {
    const g = trainingGroup(input({ other: { robotId: "dog", robotName: "Dog", status: "paused", generation: null, search: search({ status: "paused", round: 2, stop_at_round: 5 }) } }));
    expect(g.other).toMatchObject({ text: "Dog · paused, round 3 of 5", led: "paused" });
    expect(g.other?.tip).toBe("Dog's evolution is paused at round 3 of 5. Click to watch it.");
  });

  it("says Stopping… while it stops another training first, Starting… otherwise, in the main button", () => {
    expect(trainingGroup(input({ busy: true, canTrain: false, other })).main).toMatchObject({ label: "Stopping…", disabled: true });
    expect(trainingGroup(input({ busy: true, canTrain: false })).main.label).toBe("Starting…");
  });

  it("cannot start without the server, and says why", () => {
    const g = trainingGroup(input({ ready: false, canTrain: false }));
    expect(g.main).toMatchObject({ disabled: true, tip: "Training needs the Tobor server" });
    for (const status of ["running", "paused"] as const) {
      const r = trainingGroup(input({ ready: false, status }));
      expect(r.main.disabled && r.stop?.disabled).toBe(true);
    }
  });

  it("uses the rounds limit for a body search and says so in the tooltip", () => {
    const g = trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: 5, bad: false } }));
    expect(g.main.tip).toBe(`${TIPS.train}. Stops by itself after 5 more rounds (set in the Evolution panel).`);
    expect(trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: 1, bad: false } })).main.tip).toMatch(/after 1 more round /);
  });

  it("ignores the rounds limit for a brain without a search, and when the search's settings are asked first", () => {
    expect(trainingGroup(input({ rounds: { value: 5, bad: false } })).main.tip).toBe(TIPS.train);
    expect(trainingGroup(input({ search: search({ status: "stopped" }), asksSettings: true, rounds: { value: 5, bad: true } })).main.disabled).toBe(false);
  });

  it("holds Train while the rounds limit is not a number", () => {
    const g = trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: null, bad: true } }));
    expect(g.main.disabled).toBe(true);
    expect(g.main.tip).toMatch(/Stop after/);
  });

  it("passes an error on, last", () => {
    const g = trainingGroup(input({ error: "Not connected to the server." }));
    expect(g.error).toBe("Not connected to the server.");
    expect(g.parts.at(-1)).toEqual({ kind: "error", text: "Not connected to the server." });
    expect(trainingGroup(input()).error).toBeNull();
  });

  it("is disabled when the training cannot carry on", () => {
    expect(trainingGroup(input({ canTrain: false })).main.disabled).toBe(true);
  });
});

describe("stop after N more rounds", () => {
  it("is no limit when empty", () => {
    expect(readRoundsLimit("")).toEqual({ value: null, bad: false });
    expect(readRoundsLimit("  ")).toEqual({ value: null, bad: false });
  });

  it("takes a whole number of 1 or more", () => {
    expect(readRoundsLimit("3")).toEqual({ value: 3, bad: false });
    expect(readRoundsLimit(" 12 ")).toEqual({ value: 12, bad: false });
  });

  it("refuses anything else", () => {
    for (const t of ["0", "-2", "2.5", "abc", "1e"]) expect(readRoundsLimit(t).bad).toBe(true);
  });

  it("belongs to one search", () => {
    const s = { searchId: "a", text: "4" };
    expect(roundsTextFor(s, "a")).toBe("4");
    expect(roundsTextFor(s, "b")).toBe("");
    expect(roundsTextFor(s, null)).toBe("");
  });
});
