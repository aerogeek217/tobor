// Library backend abstraction. `HttpBackend` talks to the Rust server's REST
// API (crates/model/src/protocol.rs); `LocalBackend` keeps everything in
// localStorage so the editors work with no server at all.
import type {
  AdoptRequest,
  AdoptResponse,
  ApiError,
  BodySearchConfig,
  SearchDetail,
  SearchInfo,
  SearchSettings,
  CourseSpec,
  GenParams,
  Issue,
  ReinforcementConfig,
  RobotSpec,
  RunDetail,
  RunSummary,
  TrainConfig,
} from "./types";
import { hasErrors, validateCourse, validateRobot } from "../model/validate";
import { presetCourses, presetRobots } from "./presets";
import { withMovers } from "../model/movers";
import { copyReinforcement, FALLBACK_REINFORCEMENT_DEFAULTS } from "../model/learner";

export type BackendKind = "server" | "local";

export class BackendError extends Error {
  readonly status: number;
  readonly issues: Issue[];
  constructor(message: string, status = 0, issues: Issue[] = []) {
    super(message);
    this.status = status;
    this.issues = issues;
  }
}

export interface Backend {
  readonly kind: BackendKind;
  listRobots(): Promise<RobotSpec[]>;
  getRobot(id: string): Promise<RobotSpec>;
  /**
   * Save a robot. A change to the body of a robot that has a brain or a body
   * search is refused (409) unless `reset`, which deletes that brain and that
   * search first (`PUT /robots/{id}?reset=true`).
   */
  putRobot(robot: RobotSpec, opts?: { reset?: boolean }): Promise<RobotSpec>;
  deleteRobot(id: string): Promise<void>;
  listCourses(): Promise<CourseSpec[]>;
  getCourse(id: string): Promise<CourseSpec>;
  putCourse(course: CourseSpec): Promise<CourseSpec>;
  deleteCourse(id: string): Promise<void>;
  /** Server only: a procedurally generated (unsaved) course. */
  generateCourse(params: GenParams): Promise<CourseSpec>;
  /** Server only. */
  trainDefaults(): Promise<TrainConfig>;
  /** Starting values for the step-by-step learner (`GET /api/reinforcement-defaults`); the local backend answers with a fallback copy. */
  reinforcementDefaults(): Promise<ReinforcementConfig>;
  listRuns(): Promise<RunSummary[]>;
  getRun(id: string): Promise<RunDetail>;
  deleteRun(id: string): Promise<void>;
  /** Score a stopped run's newest saved brain on the standard test (`POST /api/runs/{id}/benchmark`). Server only. */
  benchmarkRun(id: string): Promise<RunSummary>;
  /** Starting values for a body search (`GET /api/search-defaults`). Server only. */
  searchDefaults(): Promise<BodySearchConfig>;
  /** Body searches (`GET /api/searches`); none without the server. */
  listSearches(): Promise<SearchInfo[]>;
  getSearch(id: string): Promise<SearchDetail>;
  deleteSearch(id: string): Promise<void>;
  /**
   * "Save as" on a changed body of a search (`POST /api/searches/{id}/bodies/{body}/adopt`):
   * a new robot named `name` with that body and its brain. Body 0 is refused.
   */
  adoptBody(searchId: string, body: number, name: string): Promise<AdoptResponse>;
  /**
   * "Revert to this body" on a stopped search (`POST /api/searches/{id}/bodies/{body}/revert`):
   * every body made from it is removed, and the search carries on from it.
   * Answers with the search as it now is.
   */
  revertBody(searchId: string, body: number): Promise<SearchDetail>;
  /**
   * Change the settings a brain without a search trains with (`PUT /api/runs/{id}/config`),
   * in any state: they hold from its next generation. Answers with the run as it now is;
   * 400 carries the issues (a fixed setting changed, or invalid settings), 409 for a body of a search.
   */
  changeRunConfig(runId: string, config: TrainConfig): Promise<RunDetail>;
  /**
   * Change a search's settings and the training settings of all its bodies
   * (`PUT /api/searches/{id}/config`), in any state: they hold when the round
   * in progress ends. Answers with the search as it now is; 400 carries the issues.
   */
  changeSearchConfig(searchId: string, settings: SearchSettings): Promise<SearchDetail>;
}

// ---------------------------------------------------------------------------

type FetchFn = typeof fetch;

export class HttpBackend implements Backend {
  readonly kind = "server" as const;
  private readonly base: string;
  private readonly fetchFn: FetchFn;

  constructor(base = "/api", fetchFn: FetchFn = (...a) => fetch(...a)) {
    this.base = base;
    this.fetchFn = fetchFn;
  }

  private async req<T>(method: string, path: string, body?: unknown): Promise<T> {
    let res: Response;
    try {
      res = await this.fetchFn(this.base + path, {
        method,
        headers: body === undefined ? undefined : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (e) {
      throw new BackendError(`Cannot reach the server (${(e as Error).message}).`, 0);
    }
    if (!res.ok) {
      let err: ApiError | null = null;
      try {
        err = (await res.json()) as ApiError;
      } catch {
        /* not JSON */
      }
      throw new BackendError(err?.message ?? `${method} ${path} failed (${res.status})`, res.status, err?.issues ?? []);
    }
    if (res.status === 204) return undefined as T;
    const text = await res.text();
    return (text ? JSON.parse(text) : undefined) as T;
  }

  listRobots = () => this.req<RobotSpec[]>("GET", "/robots");
  getRobot = (id: string) => this.req<RobotSpec>("GET", `/robots/${encodeURIComponent(id)}`);
  putRobot = (r: RobotSpec, opts?: { reset?: boolean }) => this.req<RobotSpec>("PUT", `/robots/${encodeURIComponent(r.id)}${opts?.reset ? "?reset=true" : ""}`, r);
  deleteRobot = (id: string) => this.req<void>("DELETE", `/robots/${encodeURIComponent(id)}`);
  listCourses = () => this.req<CourseSpec[]>("GET", "/courses");
  getCourse = (id: string) => this.req<CourseSpec>("GET", `/courses/${encodeURIComponent(id)}`);
  putCourse = (c: CourseSpec) => this.req<CourseSpec>("PUT", `/courses/${encodeURIComponent(c.id)}`, c);
  deleteCourse = (id: string) => this.req<void>("DELETE", `/courses/${encodeURIComponent(id)}`);
  generateCourse = (p: GenParams) => this.req<CourseSpec>("POST", "/generate-course", p);
  trainDefaults = () => this.req<TrainConfig>("GET", "/train-defaults");
  reinforcementDefaults = () => this.req<ReinforcementConfig>("GET", "/reinforcement-defaults");
  listRuns = () => this.req<RunSummary[]>("GET", "/runs");
  getRun = (id: string) => this.req<RunDetail>("GET", `/runs/${encodeURIComponent(id)}`);
  deleteRun = (id: string) => this.req<void>("DELETE", `/runs/${encodeURIComponent(id)}`);
  benchmarkRun = (id: string) => this.req<RunSummary>("POST", `/runs/${encodeURIComponent(id)}/benchmark`);
  searchDefaults = () => this.req<BodySearchConfig>("GET", "/search-defaults");
  listSearches = () => this.req<SearchInfo[]>("GET", "/searches");
  getSearch = (id: string) => this.req<SearchDetail>("GET", `/searches/${encodeURIComponent(id)}`);
  deleteSearch = (id: string) => this.req<void>("DELETE", `/searches/${encodeURIComponent(id)}`);
  adoptBody = (searchId: string, body: number, name: string) =>
    this.req<AdoptResponse>("POST", `/searches/${encodeURIComponent(searchId)}/bodies/${body}/adopt`, { name } satisfies AdoptRequest);
  revertBody = (searchId: string, body: number) => this.req<SearchDetail>("POST", `/searches/${encodeURIComponent(searchId)}/bodies/${body}/revert`);
  changeRunConfig = (runId: string, config: TrainConfig) => this.req<RunDetail>("PUT", `/runs/${encodeURIComponent(runId)}/config`, config);
  changeSearchConfig = (searchId: string, settings: SearchSettings) => this.req<SearchDetail>("PUT", `/searches/${encodeURIComponent(searchId)}/config`, settings);
}

// ---------------------------------------------------------------------------

export interface KeyValueStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

const ROBOTS_KEY = "tobor.library.robots";
const COURSES_KEY = "tobor.library.courses";
const serverOnly = (what: string) =>
  Promise.reject(new BackendError(`${what} needs the Tobor server, which is not running.`, 0));

/**
 * Library in localStorage, seeded with the presets the first time. Validates
 * like the server does, so saving behaves the same in both modes.
 */
export class LocalBackend implements Backend {
  readonly kind = "local" as const;
  private readonly store: KeyValueStore;

  constructor(store: KeyValueStore = globalThis.localStorage) {
    this.store = store;
    if (this.store.getItem(ROBOTS_KEY) === null) this.write(ROBOTS_KEY, presetRobots());
    if (this.store.getItem(COURSES_KEY) === null) this.write(COURSES_KEY, presetCourses());
  }

  private read<T>(key: string): T[] {
    try {
      return JSON.parse(this.store.getItem(key) ?? "[]") as T[];
    } catch {
      return [];
    }
  }
  private write<T>(key: string, items: T[]) {
    this.store.setItem(key, JSON.stringify(items));
  }

  private get<T extends { id: string }>(key: string, id: string, what: string): Promise<T> {
    const item = this.read<T>(key).find((x) => x.id === id);
    return item ? Promise.resolve(item) : Promise.reject(new BackendError(`No ${what} with id "${id}".`, 404));
  }

  private put<T extends { id: string }>(key: string, item: T, issues: Issue[]): Promise<T> {
    if (hasErrors(issues)) {
      return Promise.reject(
        new BackendError(
          "The spec is not valid.",
          422,
          issues.filter((i) => i.severity === "error"),
        ),
      );
    }
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(item.id)) {
      return Promise.reject(new BackendError("Ids may only contain letters, digits, '-' and '_'.", 400));
    }
    const items = this.read<T>(key);
    const i = items.findIndex((x) => x.id === item.id);
    const copy = JSON.parse(JSON.stringify(item)) as T;
    if (i >= 0) items[i] = copy;
    else items.push(copy);
    this.write(key, items);
    return Promise.resolve(copy);
  }

  private del(key: string, id: string): Promise<void> {
    this.write(
      key,
      this.read<{ id: string }>(key).filter((x) => x.id !== id),
    );
    return Promise.resolve();
  }

  listRobots = () => Promise.resolve(this.read<RobotSpec>(ROBOTS_KEY));
  getRobot = (id: string) => this.get<RobotSpec>(ROBOTS_KEY, id, "robot");
  putRobot = (r: RobotSpec) =>
    this.put(
      ROBOTS_KEY,
      r,
      validateRobot(r, { hints: false }),
    );
  deleteRobot = (id: string) => this.del(ROBOTS_KEY, id);
  // Courses saved before moving parts existed have no `movers`: read them with none.
  listCourses = () => Promise.resolve(this.read<CourseSpec>(COURSES_KEY).map(withMovers));
  getCourse = (id: string) => this.get<CourseSpec>(COURSES_KEY, id, "course").then(withMovers);
  putCourse = (c: CourseSpec) => this.put(COURSES_KEY, c, validateCourse(c));
  deleteCourse = (id: string) => this.del(COURSES_KEY, id);
  generateCourse = () => serverOnly("Generating courses");
  trainDefaults = () => serverOnly("Training");
  reinforcementDefaults = () => Promise.resolve(copyReinforcement(FALLBACK_REINFORCEMENT_DEFAULTS));
  listRuns = () => Promise.resolve([] as RunSummary[]);
  getRun = () => serverOnly("Training runs");
  deleteRun = () => serverOnly("Training runs");
  benchmarkRun = () => serverOnly("Training runs");
  searchDefaults = () => serverOnly("Body searches");
  listSearches = () => Promise.resolve([] as SearchInfo[]);
  getSearch = () => serverOnly("Body searches");
  deleteSearch = () => serverOnly("Body searches");
  adoptBody = () => serverOnly("Body searches");
  revertBody = () => serverOnly("Body searches");
  changeRunConfig = () => serverOnly("Training runs");
  changeSearchConfig = () => serverOnly("Body searches");
}

/** Probe the server; fall back to the local library if it does not answer. */
export async function detectBackend(timeoutMs = 1500, fetchFn: FetchFn = (...a) => fetch(...a)): Promise<Backend> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetchFn("/api/robots", { signal: ctrl.signal });
    if (res.ok && (res.headers.get("content-type") ?? "").includes("json")) return new HttpBackend("/api", fetchFn);
  } catch {
    /* unreachable */
  } finally {
    clearTimeout(timer);
  }
  return new LocalBackend();
}
