import { describe, expect, it } from "vitest";
import { assignKeys, MODE_KEY, PlaygroundSession } from "./playground";
import { WsClient, type SocketLike } from "./wsClient";
import { encodeTrajectory } from "./trajectory";
import { ioLayout } from "../model/layout";
import { presetCourses, presetRobots } from "./presets";
import type { ClientMsg, RobotSpec, ServerMsg } from "./types";

/** A tiny mock server behind a fake socket: answers PlaygroundStart and streams frames. */
class MockServerSocket implements SocketLike {
  binaryType = "blob";
  readyState = 1;
  received: ClientMsg[] = [];
  onopen: SocketLike["onopen"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  onmessage: SocketLike["onmessage"] = null;
  robot: RobotSpec | null = null;
  push(msg: ServerMsg) {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }
  send(data: string) {
    const msg = JSON.parse(data) as ClientMsg;
    this.received.push(msg);
    if (msg.type === "playground_start") {
      if (msg.robot.parts.length === 0) {
        this.push({ type: "error", message: "invalid robot", request_id: null, issues: [{ severity: "error", target: { type: "robot" }, message: "The robot has no parts." }] });
        return;
      }
      this.robot = msg.robot;
      this.push({
        type: "playground_started",
        layout: ioLayout(msg.robot),
        n_parts: msg.robot.parts.length,
        n_movers: (msg.course.movers ?? []).length,
        mirrored: msg.course.goal.x < msg.course.start.x,
      });
    } else if (msg.type === "playground_stop") {
      this.push({ type: "playground_stopped" });
    }
  }
  frame(obs: number[], act: number[]) {
    const n = this.robot!.parts.length;
    const data = [...Array.from({ length: n * 3 }, (_, i) => i), ...obs, ...act];
    this.onmessage?.({
      data: encodeTrajectory({ id: 0, nRobots: 1, nParts: n, nFrames: 1, extra: obs.length + act.length, fps: 60, kind: 1 }, data),
    });
  }
  close() {}
}

describe("PlaygroundSession against a mock server", () => {
  it("starts, receives frames, sends inputs, stops", () => {
    const sock = new MockServerSocket();
    const ws = new WsClient({ url: "ws://x", factory: () => sock });
    ws.connect();
    sock.onopen?.({});
    const s = new PlaygroundSession(ws);
    const robot = presetRobots().find((r) => r.id === "rover")!;
    const westward = presetCourses().find((c) => c.id === "westward")!;
    expect(s.start(robot, westward)).toBe(true);
    expect(sock.received[0]).toEqual({ type: "playground_start", robot, course: westward });
    expect(s.state).toBe("running");
    expect(s.mirrored).toBe(true);
    expect(s.actions).toEqual([0, 0]);

    const obs = Array.from({ length: 19 }, (_, i) => i / 100);
    obs[16] = 0.75; // rangefinder 1 proximity
    sock.frame(obs, [0.5, -0.5]);
    expect(s.frameCount).toBe(1);
    expect(s.frame!.part(0, 0, 1)).toEqual({ x: 3, y: 4, angle: 5 });
    const r = s.readings()!;
    expect(r.observations.length).toBe(19);
    expect(Array.from(r.actions)).toEqual([0.5, -0.5]);
    expect(s.sensorReadings().get(1)).toBeCloseTo(0.75);

    s.setAction(0, 2); // clamped
    s.setAction(1, -0.25);
    expect(s.flush()).toBe(true);
    expect(s.flush()).toBe(false); // unchanged → not resent
    expect(sock.received.at(-1)).toEqual({ type: "playground_input", actions: [1, -0.25] });

    s.reset();
    expect(sock.received.at(-1)).toEqual({ type: "playground_reset" });
    s.stop();
    expect(sock.received.at(-1)).toEqual({ type: "playground_stop" });
    expect(s.state).toBe("stopped");
    sock.frame(obs, [0, 0]);
    expect(s.frameCount).toBe(1); // frames after stop are ignored
    // The last frame is not a live reading any more.
    expect(s.readings()).toBeNull();
    expect(s.sensorReadings().size).toBe(0);
    s.dispose();
  });

  it("reports start errors with issues", () => {
    const sock = new MockServerSocket();
    const ws = new WsClient({ url: "ws://x", factory: () => sock });
    ws.connect();
    const s = new PlaygroundSession(ws);
    s.start({ id: "e", name: "e", parts: [], joints: [], sensors: [], core: 0 }, presetCourses()[0]);
    expect(s.state).toBe("error");
    expect(s.issues[0].message).toBe("The robot has no parts.");
  });

  it("surfaces errors that arrive while running, and keeps them after the stop", () => {
    const sock = new MockServerSocket();
    const ws = new WsClient({ url: "ws://x", factory: () => sock });
    ws.connect();
    const s = new PlaygroundSession(ws);
    const seen: object[] = [];
    s.onError = (m) => seen.push(m);
    s.start(presetRobots().find((r) => r.id === "rover")!, presetCourses()[0]);
    expect(s.state).toBe("running");
    sock.push({ type: "error", message: "expected 2 actions, got 3", request_id: null, issues: [] });
    sock.push({ type: "playground_stopped" });
    expect(s.state).toBe("error");
    expect(s.error).toBe("expected 2 actions, got 3");
    expect(seen).toHaveLength(1);
    // Errors answering other requests (replays) are not ours.
    s.start(presetRobots().find((r) => r.id === "rover")!, presetCourses()[0]);
    sock.push({ type: "error", message: "replay failed", request_id: 7, issues: [] });
    expect(s.state).toBe("running");
  });

  it("ends when the connection drops: the server's playground went with it", () => {
    const sock = new MockServerSocket();
    const ws = new WsClient({ url: "ws://x", factory: () => sock });
    ws.connect();
    sock.onopen?.({});
    const s = new PlaygroundSession(ws);
    let changes = 0;
    s.subscribe(() => changes++);
    s.start(presetRobots().find((r) => r.id === "rover")!, presetCourses()[0]);
    sock.frame(new Array(19).fill(0), [0, 0]);
    expect(s.state).toBe("running");
    changes = 0;
    sock.onclose?.({});
    expect(s.state).toBe("error");
    expect(s.error).toBe("The connection to the server was lost. Start again when it is back.");
    expect(changes).toBe(1);
    // Nothing is sent or shown as live after that.
    s.setAction(0, 1);
    expect(s.flush()).toBe(false);
    ws.disconnect();
    s.dispose();
  });

  it("sends an input again when sending it failed", () => {
    const sock = new MockServerSocket();
    const ws = new WsClient({ url: "ws://x", factory: () => sock });
    ws.connect();
    sock.onopen?.({});
    const s = new PlaygroundSession(ws);
    s.start(presetRobots().find((r) => r.id === "rover")!, presetCourses()[0]);
    s.setAction(0, 1);
    sock.readyState = 0; // not open at this moment
    expect(s.flush()).toBe(false);
    sock.readyState = 1;
    expect(s.flush()).toBe(true);
    expect(sock.received.at(-1)).toEqual({ type: "playground_input", actions: [1, 0] });
    s.dispose();
  });

  it("assigns distinct key pairs", () => {
    const keys = assignKeys(6).flatMap((k) => [k.plus, k.minus]);
    expect(new Set(keys).size).toBe(12);
  });

  it("never drives a joint with T, the key that leaves Test drive", () => {
    const keys = assignKeys(48).flatMap((k) => [k.plus, k.minus]);
    expect(keys).not.toContain(MODE_KEY);
    expect(MODE_KEY).toBe("t");
  });
});
