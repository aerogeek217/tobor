import { describe, expect, it } from "vitest";
import { FollowCamera } from "./followCamera";

/** Follow a target moving at `speed` m/s for `secs`, rendering at `fps`; returns the final lag. */
function lagAfter(fps: number, speed: number, secs: number): number {
  const cam = new FollowCamera(5, 1);
  const dt = 1 / fps;
  let x = 0;
  cam.update(0, 0, 0);
  for (let t = 0; t < secs; t += dt) {
    x += speed * dt;
    cam.update(x, 0, dt);
  }
  return x - cam.x;
}

describe("FollowCamera", () => {
  it("keeps a fast robot centred after settling, at any frame rate", () => {
    for (const fps of [30, 60, 144]) expect(Math.abs(lagAfter(fps, 4, 3))).toBeLessThan(0.02);
  });

  it("behaves the same at different frame rates while settling", () => {
    const a = lagAfter(30, 3, 0.5);
    const b = lagAfter(144, 3, 0.5);
    expect(Math.abs(a - b)).toBeLessThan(0.05);
  });

  it("snaps on a jump and on first use, and resets", () => {
    const cam = new FollowCamera(5, 1);
    expect(cam.update(3, 4, 0.016)).toEqual({ x: 3, y: 4 });
    cam.update(3.01, 4, 0.016);
    expect(cam.update(20, 4, 0.016)).toEqual({ x: 20, y: 4 }); // scrubbed far away
    cam.reset();
    expect(cam.active).toBe(false);
  });

  it("ignores absurd frame gaps (a hidden tab)", () => {
    const cam = new FollowCamera(5, 10);
    cam.update(0, 0, 0);
    const p = cam.update(1, 0, 30);
    expect(p.x).toBeGreaterThan(0);
    expect(p.x).toBeLessThan(1.6);
  });
});
