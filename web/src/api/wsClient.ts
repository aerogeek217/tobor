// Typed WebSocket client for /ws: JSON ClientMsg/ServerMsg text frames, binary
// trajectory frames, automatic reconnect with backoff, Hello handling.
import type { ClientMsg, ServerMsg } from "./types";
import { PROTOCOL_VERSION } from "./types";
import { decodeTrajectory, type Trajectory } from "./trajectory";

export type WsStatus = "idle" | "connecting" | "open" | "closed";

export type HelloMsg = Extract<ServerMsg, { type: "hello" }>;
type MsgOf<T extends ServerMsg["type"]> = Extract<ServerMsg, { type: T }>;

/** The subset of the browser WebSocket we use (so tests can inject a fake). */
export interface SocketLike {
  binaryType: string;
  readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketFactory = (url: string) => SocketLike;

export interface WsClientOptions {
  url?: string;
  factory?: SocketFactory;
  minDelayMs?: number;
  maxDelayMs?: number;
}

type Listener<T> = (value: T) => void;

const OPEN = 1;

export function defaultWsUrl(): string {
  const loc = globalThis.location;
  if (!loc) return "ws://127.0.0.1:7717/ws";
  return `${loc.protocol === "https:" ? "wss" : "ws"}://${loc.host}/ws`;
}

export class WsClient {
  status: WsStatus = "idle";
  hello: HelloMsg | null = null;
  /** Set when the server speaks a different protocol version. */
  versionMismatch: string | null = null;

  private socket: SocketLike | null = null;
  private readonly url: string;
  private readonly factory: SocketFactory;
  private readonly minDelay: number;
  private readonly maxDelay: number;
  private delay: number;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private wanted = false;

  private msgListeners = new Map<string, Set<Listener<ServerMsg>>>();
  private anyListeners = new Set<Listener<ServerMsg>>();
  private binListeners = new Set<Listener<Trajectory>>();
  private statusListeners = new Set<Listener<WsStatus>>();

  constructor(opts: WsClientOptions = {}) {
    this.url = opts.url ?? defaultWsUrl();
    this.factory = opts.factory ?? ((u) => new WebSocket(u) as unknown as SocketLike);
    this.minDelay = opts.minDelayMs ?? 500;
    this.maxDelay = opts.maxDelayMs ?? 10_000;
    this.delay = this.minDelay;
  }

  connect(): void {
    this.wanted = true;
    if (this.socket) return;
    this.open();
  }

  disconnect(): void {
    this.wanted = false;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onclose = s.onerror = s.onmessage = s.onopen = null;
      s.close();
    }
    this.setStatus("closed");
  }

  /** Reconnect now instead of waiting for the backoff timer. */
  retryNow(): void {
    if (this.status === "open") return;
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.delay = this.minDelay;
    if (!this.socket) this.open();
  }

  get isOpen(): boolean {
    return this.status === "open" && this.hello !== null;
  }

  /** Send a message; returns false if the socket is not open. */
  send(msg: ClientMsg): boolean {
    if (!this.socket || this.socket.readyState !== OPEN) return false;
    this.socket.send(JSON.stringify(msg));
    return true;
  }

  on<T extends ServerMsg["type"]>(type: T, fn: Listener<MsgOf<T>>): () => void {
    let set = this.msgListeners.get(type);
    if (!set) this.msgListeners.set(type, (set = new Set()));
    set.add(fn as Listener<ServerMsg>);
    return () => set!.delete(fn as Listener<ServerMsg>);
  }
  onAny(fn: Listener<ServerMsg>): () => void {
    this.anyListeners.add(fn);
    return () => this.anyListeners.delete(fn);
  }
  onBinary(fn: Listener<Trajectory>): () => void {
    this.binListeners.add(fn);
    return () => this.binListeners.delete(fn);
  }
  onStatus(fn: Listener<WsStatus>): () => void {
    this.statusListeners.add(fn);
    return () => this.statusListeners.delete(fn);
  }

  private setStatus(s: WsStatus) {
    if (this.status === s) return;
    this.status = s;
    for (const fn of this.statusListeners) fn(s);
  }

  private open() {
    this.setStatus("connecting");
    let s: SocketLike;
    try {
      s = this.factory(this.url);
    } catch {
      this.scheduleReconnect();
      return;
    }
    s.binaryType = "arraybuffer";
    this.socket = s;
    s.onopen = () => {
      this.delay = this.minDelay;
      // Status becomes "open" on open; `isOpen` additionally waits for Hello.
      this.setStatus("open");
    };
    s.onmessage = (ev) => this.handle(ev.data);
    s.onerror = () => {
      /* onclose follows */
    };
    s.onclose = () => {
      if (this.socket === s) this.socket = null;
      this.hello = null;
      this.setStatus("closed");
      if (this.wanted) this.scheduleReconnect();
    };
  }

  private scheduleReconnect() {
    if (this.timer || !this.wanted) return;
    const d = this.delay;
    this.delay = Math.min(this.maxDelay, this.delay * 2);
    this.timer = setTimeout(() => {
      this.timer = null;
      if (this.wanted && !this.socket) this.open();
    }, d);
  }

  /** Exposed for tests. */
  handle(data: unknown): void {
    if (typeof data === "string") {
      let msg: ServerMsg;
      try {
        msg = JSON.parse(data) as ServerMsg;
      } catch {
        console.warn("ws: ignoring non-JSON text frame");
        return;
      }
      if (msg.type === "hello") {
        this.hello = msg;
        this.versionMismatch =
          msg.protocol_version === PROTOCOL_VERSION
            ? null
            : `Server speaks protocol v${msg.protocol_version}, this page expects v${PROTOCOL_VERSION}.`;
        // Re-emit status so listeners can pick up `isOpen`.
        for (const fn of this.statusListeners) fn(this.status);
      }
      for (const fn of this.anyListeners) fn(msg);
      const set = this.msgListeners.get(msg.type);
      if (set) for (const fn of set) fn(msg);
      return;
    }
    if (data instanceof ArrayBuffer) {
      let traj: Trajectory;
      try {
        traj = decodeTrajectory(data);
      } catch (e) {
        console.warn("ws: bad binary frame", e);
        return;
      }
      for (const fn of this.binListeners) fn(traj);
    }
  }
}
