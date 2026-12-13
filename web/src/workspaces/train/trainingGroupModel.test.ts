import { describe, expect, it } from "vitest";
import { CONTROLS, NO_ANSWER, readRoundsLimit, trainingGroup, trainingKey, WAIT_LIMIT_MS, waitEnd, waitFor, type GroupInput, type TrainingGroup, type Wait } from "./trainingGroupModel";
import { roundsTextFor } from "./roundsLimit";

const TIPS = { train: "Carry on training this brain where it left off", pause: "Pause training" };

const input = (p: Partial<GroupInput> = {}): GroupInput => ({
  status: "stopped",
  hasBrain: true,
  generation: 1542,
  search: null,
  step: null,
  other: null,
  ready: true,
  waiting: null,
  resetOffered: true,
  resetBusy: false,
  canTrain: true,
  asksSettings: false,
  tips: TIPS,
  noSearchWhy: null,
  rounds: { value: null, bad: false },
  error: null,
  ...p,
});

const search = (p: Partial<{ status: "running" | "paused" | "stopped"; round: number; stop_at_round: number | null }> = {}) => ({ status: "running" as const, round: 10, stop_at_round: null, ...p });

const other = { robotId: "rover", robotName: "Rover", status: "running" as const, generation: 300, search: null };

/** The kinds of the group's elements, in the order they are shown. */
const order = (p: Partial<GroupInput>) => trainingGroup(input(p)).parts.map((x) => x.kind);
/** The same after the controls, which are always there. */
const after = (p: Partial<GroupInput>) => order(p).slice(CONTROLS.length);
const labels = (g: TrainingGroup) => g.parts.flatMap((x) => (x.kind === "main" ? [x.button.label] : []));
/** Every button of the section, by its label. */
const buttons = (g: TrainingGroup) => g.parts.flatMap((x) => ("button" in x ? [x.button.label] : []));

describe("the top row's training group", () => {
  it("offers Train for a robot without a brain, and says nothing about not training", () => {
    const g = trainingGroup(input({ hasBrain: false, generation: null }));
    expect(g.state).toBeNull();
    expect(g.main).toMatchObject({ action: "train", label: "Train", primary: true, disabled: false });
    expect(order({ hasBrain: false, generation: null })).toEqual([...CONTROLS]);
  });

  it("offers Train, not Train more, for a robot with a brain", () => {
    const g = trainingGroup(input());
    expect(g.state).toBeNull();
    expect(g.main).toMatchObject({ action: "train", label: "Train", tip: TIPS.train, primary: true });
  });

  it("says the brain while it trains: Pause, quiet, in the main button's place", () => {
    const g = trainingGroup(input({ status: "running" }));
    expect(g.state).toMatchObject({ text: "Training · brain 1542", short: "brain 1542", led: "live" });
    expect(g.main).toMatchObject({ action: "pause", label: "Pause", primary: false, tip: TIPS.pause, disabled: false });
    expect(after({ status: "running" })).toEqual(["state"]);
  });

  it("has no Stop: one button trains and pauses", () => {
    expect(CONTROLS).toEqual(["main", "bodySearch", "settings", "reset", "tree"]);
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const waiting of [null, "start", "pause"] as const) {
        const g = trainingGroup(input({ status, waiting, search: search({ status }) }));
        expect(buttons(g)).toEqual([status === "running" ? "Pause" : "Train", "Settings", "Reset brain", "Family tree"]);
        expect(g.parts.map((x) => x.kind)).not.toContain("stop");
      }
    }
  });

  it("carries on a training the server holds paused in memory: Train again in the main button's place", () => {
    const g = trainingGroup(input({ status: "paused" }));
    expect(g.state).toMatchObject({ text: "Paused · brain 1542", short: "Paused", led: "paused" });
    expect(g.main).toMatchObject({ action: "resume", label: "Train", primary: true, disabled: false });
    expect(g.main.tip).toBe("Carry on training where it left off");
    expect(after({ status: "paused" })).toEqual(["state"]);
  });

  it("always shows every control in one order, then the state, another robot and an error when they apply", () => {
    const error = "Not connected to the server.";
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const waiting of [null, "start", "pause"] as const) {
        for (const o of [null, other]) {
          for (const hasBrain of [false, true]) {
            for (const s of [null, search({ status })]) {
              const kinds = order({ status, waiting, other: o, error, hasBrain, search: s, ready: hasBrain });
              expect(kinds.slice(0, CONTROLS.length)).toEqual([...CONTROLS]);
              const expected = [status !== "stopped" || waiting ? ["state"] : [], o ? ["other"] : [], ["error"]].flat();
              expect(kinds.slice(CONTROLS.length)).toEqual(expected);
            }
          }
        }
      }
    }
  });

  it("never says Train more or Resume", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const hasBrain of [false, true]) {
        for (const s of [null, search({ status: status === "stopped" ? "stopped" : status })]) {
          const g = trainingGroup(input({ status, hasBrain, search: s, ready: hasBrain }));
          const words = [...labels(g), g.main.tip, g.state?.tip ?? ""].join(" ");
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
    expect(after({ other })).toEqual(["other"]);
  });

  it("names another robot's body search, paused", () => {
    const g = trainingGroup(input({ other: { robotId: "dog", robotName: "Dog", status: "paused", generation: null, search: search({ status: "paused", round: 2, stop_at_round: 5 }) } }));
    expect(g.other).toMatchObject({ text: "Dog · paused, round 3 of 5", led: "paused" });
    expect(g.other?.tip).toBe("Dog's evolution is paused at round 3 of 5. Click to watch it.");
  });


  it("cannot start without the server, and says why", () => {
    const g = trainingGroup(input({ ready: false, canTrain: false }));
    expect(g.main).toMatchObject({ disabled: true, tip: "Training needs the Tobor server" });
    for (const status of ["running", "paused"] as const) {
      const r = trainingGroup(input({ ready: false, status }));
      expect(r.main).toMatchObject({ disabled: true, tip: "Training needs the Tobor server" });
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

describe("the training section's other controls", () => {
  it("offers Settings in every state, the change of settings for a robot with a brain or a search", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      const g = trainingGroup(input({ status }));
      expect(g.settings).toMatchObject({ action: "settings", label: "Settings", disabled: false });
      expect(g.settingsOpens).toBe("change");
    }
    expect(trainingGroup(input({ hasBrain: false, search: search({ status: "stopped" }) })).settingsOpens).toBe("change");
  });

  it("opens the new training's settings for a robot with neither brain nor search", () => {
    const g = trainingGroup(input({ hasBrain: false, generation: null }));
    expect(g.settingsOpens).toBe("new");
    expect(g.settings.disabled).toBe(false);
  });

  it("holds Settings only without the server", () => {
    expect(trainingGroup(input({ ready: false })).settings).toMatchObject({ disabled: true, tip: "Training needs the Tobor server" });
  });

  it("offers Reset brain while it is offered, and says why not otherwise", () => {
    expect(trainingGroup(input()).reset).toMatchObject({ label: "Reset brain", disabled: false, tip: "Deletes the brain" });
    expect(trainingGroup(input({ search: search({ status: "stopped" }) })).reset.tip).toBe("Deletes the brain and its body search");
    expect(trainingGroup(input({ hasBrain: false, generation: null, resetOffered: false })).reset).toMatchObject({ disabled: true, tip: "No brain yet" });
    expect(trainingGroup(input({ status: "running", resetOffered: false })).reset).toMatchObject({ disabled: true, tip: "Pause training first" });
    expect(trainingGroup(input({ status: "running", resetOffered: false, waiting: "pause" })).reset).toMatchObject({ disabled: true, tip: "Pause training first" });
    // Held paused in the server's memory, it is not saved yet.
    expect(trainingGroup(input({ status: "paused", resetOffered: false })).reset).toMatchObject({ disabled: true, tip: "Train and pause it once first" });
    expect(trainingGroup(input({ resetBusy: true })).reset).toMatchObject({ disabled: true, spinner: true, label: "Reset brain" });
  });

  it("offers the family tree only for a robot with a body search", () => {
    expect(trainingGroup(input()).tree).toMatchObject({ label: "Family tree", disabled: true, tip: "No body search yet" });
    expect(trainingGroup(input({ noSearchWhy: "Not with this brain." })).tree).toMatchObject({ disabled: true, tip: "No body search with this brain" });
    for (const status of ["stopped", "running", "paused"] as const) {
      expect(trainingGroup(input({ status, search: search({ status }) })).tree).toMatchObject({ disabled: false, tip: "Opens the Evolution panel in Lab" });
    }
  });

  it("keeps its tooltips short, never asking how, what or which", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const hasBrain of [false, true]) {
        for (const waiting of [null, "start", "pause"] as const) {
          const g = trainingGroup(input({ status, hasBrain, waiting, resetOffered: hasBrain && status === "stopped" }));
          for (const b of [g.settings, g.reset, g.tree]) {
            expect(b.tip).not.toMatch(/^(How|What|Which)\b/);
            expect(b.tip).not.toMatch(/practi[cs]e|resume|train more|\bstop/i);
            expect(b.tip.length).toBeLessThan(45);
          }
        }
      }
    }
  });
});

describe("a button that answers at once", () => {
  it("spins the main button while it starts, and says Starting… with a spinner for a dot", () => {
    const g = trainingGroup(input({ waiting: "start" }));
    expect(g.main).toMatchObject({ label: "Train", spinner: true, disabled: true });
    expect(g.state).toMatchObject({ text: "Starting…", short: "Starting…", led: "wait" });
  });

  it("says Starting… while it carries on a paused training", () => {
    const g = trainingGroup(input({ status: "paused", waiting: waitFor("resume") }));
    expect(g.main).toMatchObject({ label: "Train", spinner: true, disabled: true });
    expect(g.state?.text).toBe("Starting…");
  });

  it("spins Pause while it pauses, keeping its label", () => {
    const g = trainingGroup(input({ status: "running", waiting: waitFor("pause") }));
    expect(g.main).toMatchObject({ label: "Pause", spinner: true, disabled: true });
    expect(g.state).toMatchObject({ text: "Pausing…", led: "wait" });
  });

  it("keeps every label while it waits: no Starting… or Pausing… on a button", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      for (const waiting of ["start", "pause"] as const) {
        for (const o of [null, other]) {
          const g = trainingGroup(input({ status, waiting, other: o }));
          expect(labels(g)).toEqual([status === "running" ? "Pause" : "Train"]);
        }
      }
    }
  });

  it("spins nothing while nothing waits", () => {
    for (const status of ["stopped", "running", "paused"] as const) {
      const g = trainingGroup(input({ status }));
      expect([g.main, g.settings, g.reset, g.tree].some((b) => b.spinner)).toBe(false);
    }
  });
});

describe("when a wait ends", () => {
  const brain = { id: "b1" };
  const key = (status: "stopped" | "running" | "paused", s: { id: string } | null = null, b: { id: string } | null = brain) => trainingKey({ brain: b, search: s, status });
  const wait = (kind: Wait["kind"], from: string): Wait => ({ kind, from, since: 1000 });

  it("goes on while the training is as it was at the click", () => {
    expect(waitEnd(wait("start", key("stopped")), { status: "stopped", key: key("stopped") }, 2000)).toBeNull();
    expect(waitEnd(wait("pause", key("running")), { status: "running", key: key("running") }, 2000)).toBeNull();
  });

  it("ends when the training changes from what it was", () => {
    expect(waitEnd(wait("start", key("stopped")), { status: "running", key: key("running") }, 2000)).toBe("answered");
    expect(waitEnd(wait("start", key("paused")), { status: "running", key: key("running") }, 2000)).toBe("answered");
    // A pause is answered once the training is saved and unloaded: the server calls that stopped.
    expect(waitEnd(wait("pause", key("running")), { status: "stopped", key: key("stopped") }, 2000)).toBe("answered");
    expect(waitEnd(wait("pause", key("running", { id: "s1" })), { status: "stopped", key: key("stopped", { id: "s1" }) }, 2000)).toBe("answered");
  });

  it("ends a first start when the new brain trains", () => {
    const from = trainingKey({ brain: null, search: null, status: "stopped" });
    expect(waitEnd(wait("start", from), { status: "running", key: key("running") }, 2000)).toBe("answered");
  });

  it("waits through the stop of the robot's own brain until its body search runs", () => {
    const from = key("running");
    expect(waitEnd(wait("start", from), { status: "stopped", key: key("stopped") }, 2000)).toBeNull();
    expect(waitEnd(wait("start", from), { status: "running", key: key("running", { id: "s1" }) }, 3000)).toBe("answered");
  });

  it("gives up after 30 s without an answer", () => {
    const w = wait("pause", key("running"));
    const same = { status: "running" as const, key: key("running") };
    expect(WAIT_LIMIT_MS).toBe(30_000);
    expect(waitEnd(w, same, 1000 + WAIT_LIMIT_MS - 1)).toBeNull();
    expect(waitEnd(w, same, 1000 + WAIT_LIMIT_MS)).toBe("timeout");
    expect(NO_ANSWER).toBe("No answer from the server.");
  });

  it("knows which wait each button begins", () => {
    expect(waitFor("train")).toBe("start");
    expect(waitFor("resume")).toBe("start");
    expect(waitFor("pause")).toBe("pause");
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
