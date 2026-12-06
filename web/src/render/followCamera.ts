// A frame-rate independent follow camera. Exponential smoothing by elapsed
// time (not per frame), plus a velocity lead that cancels the steady lag an
// exponential follower would otherwise have behind a moving target, so a
// fast robot stays centred. Large jumps (scrubbing, reset) snap.

export class FollowCamera {
  x = NaN;
  y = NaN;
  private vx = 0;
  private vy = 0;
  private tx = NaN;
  private ty = NaN;

  /**
   * @param rate   1/s; higher follows tighter.
   * @param snapDistance a target jump larger than this (metres) snaps the camera.
   */
  constructor(
    public rate = 5,
    public snapDistance = 1,
  ) {}

  get active(): boolean {
    return Number.isFinite(this.x);
  }

  reset(): void {
    this.x = this.y = this.tx = this.ty = NaN;
    this.vx = this.vy = 0;
  }

  /** Place the camera without smoothing (e.g. after a manual pan). */
  place(x: number, y: number): void {
    this.x = x;
    this.y = y;
    this.tx = this.ty = NaN;
    this.vx = this.vy = 0;
  }

  /** Advance by `dt` seconds toward the target; returns the camera position. */
  update(targetX: number, targetY: number, dt: number): { x: number; y: number } {
    const step = Math.max(0, Math.min(dt, 0.1));
    const jumped = Number.isFinite(this.tx) && Math.hypot(targetX - this.tx, targetY - this.ty) > this.snapDistance;
    if (!this.active || jumped) {
      this.x = this.tx = targetX;
      this.y = this.ty = targetY;
      this.vx = this.vy = 0;
      return { x: this.x, y: this.y };
    }
    if (!Number.isFinite(this.tx)) {
      // Placed by hand (after a zoom or pan): start following from here.
      this.tx = targetX;
      this.ty = targetY;
      return { x: this.x, y: this.y };
    }
    if (step > 0) {
      // Target velocity, low-passed so frame jitter does not shake the view.
      const kv = 1 - Math.exp(-step * 10);
      this.vx += ((targetX - this.tx) / step - this.vx) * kv;
      this.vy += ((targetY - this.ty) / step - this.vy) * kv;
      // Lead the target by exactly the steady lag this follower would have
      // at this step size (v·dt·(1−k)/k, ≈ v/rate), so it ends up centred.
      const k = 1 - Math.exp(-step * this.rate);
      const lead = (step * (1 - k)) / k;
      const ax = targetX + this.vx * lead;
      const ay = targetY + this.vy * lead;
      this.x += (ax - this.x) * k;
      this.y += (ay - this.y) * k;
    }
    this.tx = targetX;
    this.ty = targetY;
    return { x: this.x, y: this.y };
  }
}
