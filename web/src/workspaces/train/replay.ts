// Replay requests over the shared socket: request ids, matching the JSON
// `replay` header to its binary trajectory, rejecting stale answers, and an
// LRU cache of decoded replays capped by memory.
import type { ClientMsg, CourseRef, ReplayHeader, ReplayWho, ServerMsg } from "../../api/types";
import type { Trajectory } from "../../api/trajectory";

export interface Replay {
  key: string;
  /** `courseKey` of the course it was asked for on. */
  course: string;
  header: ReplayHeader;
  traj: Trajectory;
  /** Bytes held by the trajectory data. */
  bytes: number;
}

export function whoKey(w: ReplayWho): string {
  return w.type === "champion" ? "champion" : `swarm${w.count}`;
}

/** Cheap stable string hash (FNV-1a) for inline course keys. */
export function hashString(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(36);
}

export function courseKey(c: CourseRef): string {
  if (c.type === "library") return `lib:${c.id}`;
  if (c.type === "generated") {
    const p = c.params;
    return `gen:${p.seed}:${p.difficulty.toFixed(3)}:${p.scale.toFixed(4)}:${p.length.toFixed(3)}:${p.features.join(",")}`;
  }
  if (c.type === "run_generated") return `rungen:${c.seed}:${c.difficulty.toFixed(3)}`;
  return `inline:${hashString(JSON.stringify(c.course))}`;
}

export function replayKey(runId: string, generation: number, course: CourseRef | string, who: ReplayWho): string {
  return `${runId}|${generation}|${typeof course === "string" ? course : courseKey(course)}|${whoKey(who)}`;
}

/** LRU cache of replays, bounded by total trajectory bytes (the newest entry is always kept). */
export class ReplayCache {
  private map = new Map<string, Replay>();
  private total = 0;
  readonly maxBytes: number;

  constructor(maxBytes = 160 * 1024 * 1024) {
    this.maxBytes = maxBytes;
  }

  get size(): number {
    return this.map.size;
  }
  get bytes(): number {
    return this.total;
  }

  get(key: string): Replay | undefined {
    const r = this.map.get(key);
    if (r) {
      // Refresh recency.
      this.map.delete(key);
      this.map.set(key, r);
    }
    return r;
  }

  has(key: string): boolean {
    return this.map.has(key);
  }

  put(r: Replay): void {
    const old = this.map.get(r.key);
    if (old) {
      this.total -= old.bytes;
      this.map.delete(r.key);
    }
    this.map.set(r.key, r);
    this.total += r.bytes;
    for (const [k, v] of this.map) {
      if (this.total <= this.maxBytes || this.map.size <= 1) break;
      if (k === r.key) continue;
      this.map.delete(k);
      this.total -= v.bytes;
    }
  }

  clear(): void {
    this.map.clear();
    this.total = 0;
  }

  /** Drop every replay on the course with this `courseKey`. */
  dropCourse(course: string): void {
    for (const [k, v] of this.map) {
      if (v.course !== course) continue;
      this.map.delete(k);
      this.total -= v.bytes;
    }
  }

  keys(): string[] {
    return [...this.map.keys()];
  }
}

export interface ReplayTransport {
  send(msg: ClientMsg): boolean;
  on<T extends ServerMsg["type"]>(type: T, fn: (m: Extract<ServerMsg, { type: T }>) => void): () => void;
  onBinary(fn: (t: Trajectory) => void): () => void;
}

export interface ReplayParams {
  runId: string;
  generation: number | null;
  course: CourseRef;
  who: ReplayWho;
}

export type ReplayResult = { ok: true; replay: Replay; requestId: number } | { ok: false; error: string; requestId: number };

interface Pending {
  params: ReplayParams;
  header: ReplayHeader | null;
  sentAt: number;
}

/**
 * Sends ReplayRequests and resolves answers. Only the most recent request is
 * "current": answers to older ones are still cached (they are valid replays)
 * but are not delivered, so a fast timeline drag never shows an out-of-date
 * replay.
 */
export class ReplayClient {
  readonly cache: ReplayCache;
  private seq = 1;
  private current = 0;
  private pending = new Map<number, Pending>();
  private byReplayId = new Map<number, number>();
  private listeners = new Set<(r: ReplayResult) => void>();
  private unsub: Array<() => void> = [];
  private readonly t: ReplayTransport;
  private readonly now: () => number;
  readonly timeoutMs: number;

  /**
   * @param opts.idBase first request id. Every client on the same socket needs
   *   its own range, so that one never takes another's answers.
   */
  constructor(transport: ReplayTransport, cache = new ReplayCache(), opts: { now?: () => number; timeoutMs?: number; idBase?: number } = {}) {
    this.t = transport;
    this.seq = opts.idBase ?? 1;
    this.cache = cache;
    this.now = opts.now ?? (() => Date.now());
    this.timeoutMs = opts.timeoutMs ?? 30_000;
    this.unsub.push(
      transport.on("replay", (m) => this.onHeader(m.request_id, m.header)),
      transport.on("error", (m) => {
        if (m.request_id === null) return;
        const p = this.pending.get(m.request_id);
        if (!p) return;
        this.pending.delete(m.request_id);
        if (m.request_id === this.current) this.emit({ ok: false, error: m.message, requestId: m.request_id });
      }),
      transport.onBinary((traj) => this.onBinary(traj)),
    );
  }

  dispose(): void {
    for (const u of this.unsub) u();
    this.unsub = [];
    this.listeners.clear();
  }

  onResult(fn: (r: ReplayResult) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(r: ReplayResult) {
    for (const fn of this.listeners) fn(r);
  }

  /** The id of the request whose answer will be delivered (0 if none). */
  get currentRequest(): number {
    return this.current;
  }

  get isLoading(): boolean {
    return this.current !== 0 && this.pending.has(this.current);
  }

  /** Forget the current request, so its answer is cached but not delivered. */
  cancel(): void {
    this.current = 0;
  }

  /**
   * A saved course was changed or deleted. Its replays show the course as it
   * was (a replay carries its course), and they are cached under the course's
   * id: drop them, and neither keep nor deliver an answer already on its way.
   * Whoever waits for such an answer is told it failed.
   */
  forgetCourse(id: string): void {
    const course = courseKey({ type: "library", id });
    this.cache.dropCourse(course);
    for (const [requestId, p] of this.pending) {
      if (courseKey(p.params.course) !== course) continue;
      this.pending.delete(requestId);
      if (p.header) this.byReplayId.delete(p.header.replay_id);
      if (requestId === this.current) {
        this.current = 0;
        this.emit({ ok: false, error: "The course was changed.", requestId });
      }
    }
  }

  /**
   * Request a replay. Served from the cache when the generation is known and
   * cached (returns the cached replay synchronously in that case).
   */
  request(p: ReplayParams): { requestId: number; cached: Replay | null; sent: boolean } {
    this.expire();
    const requestId = this.seq++;
    this.current = requestId;
    if (p.generation !== null) {
      const hit = this.cache.get(replayKey(p.runId, p.generation, p.course, p.who));
      if (hit) {
        this.current = 0;
        return { requestId, cached: hit, sent: false };
      }
    }
    this.pending.set(requestId, { params: p, header: null, sentAt: this.now() });
    const sent = this.t.send({
      type: "replay_request",
      request_id: requestId,
      run_id: p.runId,
      generation: p.generation,
      course: p.course,
      who: p.who,
    });
    if (!sent) {
      this.pending.delete(requestId);
      queueMicrotask(() => {
        if (this.current === requestId) this.emit({ ok: false, error: "Not connected to the server.", requestId });
      });
    }
    return { requestId, cached: null, sent };
  }

  private expire() {
    const now = this.now();
    for (const [id, p] of this.pending) {
      if (now - p.sentAt > this.timeoutMs) {
        this.pending.delete(id);
        if (p.header) this.byReplayId.delete(p.header.replay_id);
        if (id === this.current) this.emit({ ok: false, error: "The server did not answer the request for this attempt.", requestId: id });
      }
    }
  }

  /** Called by a periodic timer to surface timeouts. */
  poll(): void {
    this.expire();
  }

  private onHeader(requestId: number, header: ReplayHeader) {
    const p = this.pending.get(requestId);
    if (!p) return;
    p.header = header;
    this.byReplayId.set(header.replay_id, requestId);
  }

  private onBinary(traj: Trajectory) {
    if (!traj.isReplay) return;
    const requestId = this.byReplayId.get(traj.header.id);
    if (requestId === undefined) return;
    this.byReplayId.delete(traj.header.id);
    const p = this.pending.get(requestId);
    if (!p || !p.header) return;
    this.pending.delete(requestId);
    const h = p.header;
    const problem = checkConsistent(h, traj);
    if (problem) {
      if (requestId === this.current) this.emit({ ok: false, error: problem, requestId });
      return;
    }
    const replay: Replay = {
      key: replayKey(p.params.runId, h.generation, p.params.course, p.params.who),
      course: courseKey(p.params.course),
      header: h,
      traj,
      bytes: traj.data.byteLength,
    };
    this.cache.put(replay);
    if (requestId === this.current) {
      this.current = 0;
      this.emit({ ok: true, replay, requestId });
    }
  }
}

/** Describe a mismatch between the JSON header and the binary message, or null. */
export function checkConsistent(h: ReplayHeader, traj: Trajectory): string | null {
  const t = traj.header;
  if (t.nRobots !== h.robots.length) return `The attempt has ${t.nRobots} robots but its header lists ${h.robots.length}.`;
  if (t.nParts !== h.n_parts || t.nFrames !== h.n_frames || t.extra !== h.extra || t.nMovers !== (h.n_movers ?? 0)) return "The attempt data does not match its header.";
  return null;
}
