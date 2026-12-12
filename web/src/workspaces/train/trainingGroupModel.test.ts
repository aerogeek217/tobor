import { describe, expect, it } from "vitest";
import { readRoundsLimit, trainingGroup, type GroupInput } from "./trainingGroupModel";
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

const actions = (p: Partial<GroupInput>) => trainingGroup(input(p)).buttons.map((b) => b.action);

describe("the top row's training group", () => {
  it("offers Train for a robot without a brain, and says nothing about not training", () => {
    const g = trainingGroup(input({ hasBrain: false, generation: null }));
    expect(g.state).toBeNull();
    expect(g.buttons).toHaveLength(1);
    expect(g.buttons[0]).toMatchObject({ action: "train", label: "Train", primary: true, disabled: false });
  });

  it("offers Train more for a robot with a brain", () => {
    const g = trainingGroup(input());
    expect(g.state).toBeNull();
    expect(g.buttons[0]).toMatchObject({ action: "train", label: "Train more", tip: TIPS.train, primary: true });
  });

  it("says the brain while it trains, with Pause and Stop, both quiet", () => {
    const g = trainingGroup(input({ status: "running" }));
    expect(g.state).toMatchObject({ text: "Training · brain 1542", short: "brain 1542", led: "live" });
    expect(g.buttons.map((b) => [b.action, b.primary])).toEqual([
      ["pause", false],
      ["stop", false],
    ]);
    expect(g.buttons[0].tip).toBe(TIPS.pause);
  });

  it("says paused with Resume and Stop", () => {
    const g = trainingGroup(input({ status: "paused" }));
    expect(g.state).toMatchObject({ text: "Paused · brain 1542", short: "Paused", led: "paused" });
    expect(actions({ status: "paused" })).toEqual(["resume", "stop"]);
    expect(g.buttons[0].primary).toBe(true);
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
    expect(g.state?.tip).toBe("Evolution is paused at round 11. Resume carries on exactly where it was.");
    expect(g.buttons[0].tip).toBe("Carry on with the evolution exactly where it was");
  });

  it("names another robot that trains, keeping Train more for this one", () => {
    const g = trainingGroup(
      input({ other: { robotId: "rover", robotName: "Rover", status: "running", generation: 300, search: null } }),
    );
    expect(g.other).toMatchObject({ robotId: "rover", text: "Rover · training, brain 300", short: "Rover", led: "live" });
    expect(g.other?.tip).toMatch(/Click to watch it/);
    expect(g.buttons.map((b) => b.label)).toEqual(["Train more"]);
  });

  it("names another robot's body search, paused", () => {
    const g = trainingGroup(input({ other: { robotId: "dog", robotName: "Dog", status: "paused", generation: null, search: search({ status: "paused", round: 2, stop_at_round: 5 }) } }));
    expect(g.other).toMatchObject({ text: "Dog · paused, round 3 of 5", led: "paused" });
    expect(g.other?.tip).toBe("Dog's evolution is paused at round 3 of 5. Click to watch it.");
  });

  it("says Stopping… while it stops another training first, Starting… otherwise", () => {
    const other = { robotId: "rover", robotName: "Rover", status: "running" as const, generation: 3, search: null };
    expect(trainingGroup(input({ busy: true, canTrain: false, other })).buttons[0]).toMatchObject({ label: "Stopping…", disabled: true });
    expect(trainingGroup(input({ busy: true, canTrain: false })).buttons[0].label).toBe("Starting…");
  });

  it("cannot start without the server, and says why", () => {
    const g = trainingGroup(input({ ready: false, canTrain: false }));
    expect(g.buttons[0]).toMatchObject({ disabled: true, tip: "Training needs the Tobor server" });
    const r = trainingGroup(input({ ready: false, status: "running" }));
    expect(r.buttons.every((b) => b.disabled)).toBe(true);
  });

  it("uses the rounds limit for a body search and says so in the tooltip", () => {
    const g = trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: 5, bad: false } }));
    expect(g.buttons[0].tip).toBe(`${TIPS.train}. Stops by itself after 5 more rounds (set in the Evolution panel).`);
    expect(trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: 1, bad: false } })).buttons[0].tip).toMatch(/after 1 more round /);
  });

  it("ignores the rounds limit for a brain without a search, and when the search's settings are asked first", () => {
    expect(trainingGroup(input({ rounds: { value: 5, bad: false } })).buttons[0].tip).toBe(TIPS.train);
    expect(trainingGroup(input({ search: search({ status: "stopped" }), asksSettings: true, rounds: { value: 5, bad: true } })).buttons[0].disabled).toBe(false);
  });

  it("holds Train more while the rounds limit is not a number", () => {
    const g = trainingGroup(input({ search: search({ status: "stopped" }), rounds: { value: null, bad: true } }));
    expect(g.buttons[0].disabled).toBe(true);
    expect(g.buttons[0].tip).toMatch(/Stop after/);
  });

  it("passes an error on", () => {
    expect(trainingGroup(input({ error: "Not connected to the server." })).error).toBe("Not connected to the server.");
    expect(trainingGroup(input()).error).toBeNull();
  });

  it("is disabled when the training cannot carry on", () => {
    expect(trainingGroup(input({ canTrain: false })).buttons[0].disabled).toBe(true);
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
