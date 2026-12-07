import { describe, expect, it, vi } from "vitest";
import { WsClient, type SocketLike } from "./wsClient";
import { encodeTrajectory } from "./trajectory";
import { PROTOCOL_VERSION } from "./types";

class FakeSocket implements SocketLike {
  binaryType = "blob";
  readyState = 0;
  sent: string[] = [];
  onopen: SocketLike["onopen"] = null;
  onclose: SocketLike["onclose"] = null;
  onerror: SocketLike["onerror"] = null;
  onmessage: SocketLike["onmessage"] = null;
  send(d: string) {
    this.sent.push(d);
  }
  close() {
    this.readyState = 3;
    this.onclose?.({});
  }
  open() {
    this.readyState = 1;
    this.onopen?.({});
  }
}

describe("WsClient", () => {
  it("handles hello, typed messages, binary frames and reconnects", () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const c = new WsClient({ url: "ws://x/ws", factory: () => (sockets.push(new FakeSocket()), sockets.at(-1)!), minDelayMs: 100 });
    const statuses: string[] = [];
    c.onStatus((s) => statuses.push(s));
    c.connect();
    expect(sockets[0].binaryType).toBe("arraybuffer");
    expect(c.send({ type: "playground_reset" })).toBe(false);
    sockets[0].open();
    expect(c.isOpen).toBe(false); // waits for Hello
    sockets[0].onmessage!({ data: JSON.stringify({ type: "hello", protocol_version: PROTOCOL_VERSION, threads: 16, active_run: null }) });
    expect(c.isOpen).toBe(true);
    expect(c.versionMismatch).toBeNull();

    const started = vi.fn();
    c.on("playground_started", started);
    sockets[0].onmessage!({ data: JSON.stringify({ type: "playground_started", layout: { inputs: [], outputs: [] }, n_parts: 3, n_movers: 0, mirrored: true }) });
    expect(started).toHaveBeenCalledWith(expect.objectContaining({ n_parts: 3, mirrored: true }));

    const frames = vi.fn();
    c.onBinary(frames);
    sockets[0].onmessage!({ data: encodeTrajectory({ id: 0, nRobots: 1, nParts: 1, nFrames: 1, extra: 0, fps: 60, kind: 1 }, [1, 2, 3]) });
    expect(frames.mock.calls[0][0].part(0, 0, 0)).toEqual({ x: 1, y: 2, angle: 3 });

    expect(c.send({ type: "playground_input", actions: [0.5, -1] })).toBe(true);
    expect(JSON.parse(sockets[0].sent[0])).toEqual({ type: "playground_input", actions: [0.5, -1] });

    sockets[0].close();
    expect(c.hello).toBeNull();
    expect(sockets).toHaveLength(1);
    vi.advanceTimersByTime(100);
    expect(sockets).toHaveLength(2);
    sockets[1].onclose!({});
    vi.advanceTimersByTime(150);
    expect(sockets).toHaveLength(2); // backoff doubled to 200 ms
    vi.advanceTimersByTime(60);
    expect(sockets).toHaveLength(3);
    c.disconnect();
    vi.advanceTimersByTime(10_000);
    expect(sockets).toHaveLength(3);
    expect(statuses).toContain("open");
    vi.useRealTimers();
  });
  it("flags protocol version mismatches", () => {
    const c = new WsClient({ url: "ws://x", factory: () => new FakeSocket() });
    c.handle(JSON.stringify({ type: "hello", protocol_version: 99, threads: 1, active_run: null }));
    expect(c.versionMismatch).toMatch(/v99/);
  });
});
