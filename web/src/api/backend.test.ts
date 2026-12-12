import { describe, expect, it } from "vitest";
import { BackendError, HttpBackend, LocalBackend, type KeyValueStore } from "./backend";
import { emptyRobot } from "../model/robot";

class MemStore implements KeyValueStore {
  m = new Map<string, string>();
  getItem(k: string) {
    return this.m.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    this.m.set(k, v);
  }
}

describe("LocalBackend", () => {
  it("seeds presets once and round-trips saves", async () => {
    const store = new MemStore();
    const b = new LocalBackend(store);
    const robots = await b.listRobots();
    expect(robots.map((r) => r.id)).toEqual(expect.arrayContaining(["rover", "biped"]));
    const rover = await b.getRobot("rover");
    rover.name = "Rover II";
    await b.putRobot(rover);
    const again = new LocalBackend(store); // does not reseed
    expect((await again.getRobot("rover")).name).toBe("Rover II");
    await again.deleteRobot("rover");
    await expect(again.getRobot("rover")).rejects.toBeInstanceOf(BackendError);
  });
  it("rejects invalid specs with issues, like the server", async () => {
    const b = new LocalBackend(new MemStore());
    const err = await b.putRobot(emptyRobot("x", "x")).catch((e) => e);
    expect(err).toBeInstanceOf(BackendError);
    expect(err.issues[0].message).toBe("The robot has no parts.");
    await expect(b.generateCourse()).rejects.toThrow(/server/);
  });
});

describe("HttpBackend", () => {
  it("calls the documented routes and surfaces ApiError issues", async () => {
    const calls: Array<[string, string | undefined, string | undefined]> = [];
    const fake = (async (url: string, init?: RequestInit) => {
      calls.push([url, init?.method, init?.body as string | undefined]);
      if (init?.method === "PUT") {
        return new Response(
          JSON.stringify({ message: "invalid robot", issues: [{ severity: "error", target: { type: "joint", id: 2 }, message: "A servo needs angle limits." }] }),
          { status: 422, headers: { "content-type": "application/json" } },
        );
      }
      if (init?.method === "DELETE") return new Response(null, { status: 204 });
      return new Response("[]", { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
    const b = new HttpBackend("/api", fake);
    expect(await b.listCourses()).toEqual([]);
    await b.deleteRobot("a b");
    const err = await b.putRobot(emptyRobot("r1", "R")).catch((e) => e);
    expect(err).toBeInstanceOf(BackendError);
    expect(err.status).toBe(422);
    expect(err.issues[0].target).toEqual({ type: "joint", id: 2 });
    await b.generateCourse({ seed: 1, difficulty: 0.5, scale: 1, length: 30, features: ["flat"] });
    expect(calls.map((c) => [c[0], c[1]])).toEqual([
      ["/api/courses", "GET"],
      ["/api/robots/a%20b", "DELETE"],
      ["/api/robots/r1", "PUT"],
      ["/api/generate-course", "POST"],
    ]);
    expect(JSON.parse(calls[2][2]!)).toEqual(emptyRobot("r1", "R"));
  });
});

describe("HttpBackend under one robot, one brain", () => {
  it("saves with reset=true only when asked, and sends only the name when saving a body", async () => {
    const calls: Array<[string, string | undefined, string | undefined]> = [];
    const fake = (async (url: string, init?: RequestInit) => {
      calls.push([url, init?.method, init?.body as string | undefined]);
      return new Response(init?.method === "PUT" ? (init.body as string) : JSON.stringify({ robot: emptyRobot("rover", "Rover"), run: {} }), { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
    const b = new HttpBackend("/api", fake);
    await b.putRobot(emptyRobot("rover", "Rover"));
    await b.putRobot(emptyRobot("rover", "Rover"), { reset: true });
    await b.adoptBody("s1", 4, "Rover body 4");
    expect(calls.map((c) => c[0])).toEqual(["/api/robots/rover", "/api/robots/rover?reset=true", "/api/searches/s1/bodies/4/adopt"]);
    expect(JSON.parse(calls[2][2]!)).toEqual({ name: "Rover body 4" });
  });
  it("reverts a search to a body with a POST and no request body, and needs the server without one", async () => {
    const calls: Array<[string, string | undefined, unknown]> = [];
    const fake = (async (url: string, init?: RequestInit) => {
      calls.push([url, init?.method, init?.body]);
      return new Response(JSON.stringify({ info: { id: "s 1" } }), { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
    const d = await new HttpBackend("/api", fake).revertBody("s 1", 6);
    expect(calls).toEqual([["/api/searches/s%201/bodies/6/revert", "POST", undefined]]);
    expect(d.info.id).toBe("s 1");
    await expect(new LocalBackend(new MemStore()).revertBody()).rejects.toThrow(/server/);
  });
});
