import { formatMetres, gridSteps, visibleBox, worldToScreen, type Viewport } from "./viewport";
import { theme } from "./theme";

/** Clear the canvas to one colour, with no grid (Play's arenas). */
export function clearView(ctx: CanvasRenderingContext2D, v: Viewport, color: string = theme.bg): void {
  ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, v.width, v.height);
}

/** Clear the canvas and draw the adaptive metre grid with edge labels. */
export function drawGrid(ctx: CanvasRenderingContext2D, v: Viewport, opts: { labels?: boolean } = {}): void {
  const { dpr } = v;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, v.width, v.height);

  const { minor, major } = gridSteps(v.scale, 16);
  const box = visibleBox(v);
  const lines = (step: number, style: string, skip?: number) => {
    ctx.beginPath();
    const x0 = Math.ceil(box.minX / step) * step;
    for (let x = x0; x <= box.maxX; x += step) {
      if (skip && Math.abs(x / skip - Math.round(x / skip)) < 1e-6) continue;
      const sx = Math.round(worldToScreen(v, { x, y: 0 }).x) + 0.5;
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, v.height);
    }
    const y0 = Math.ceil(box.minY / step) * step;
    for (let y = y0; y <= box.maxY; y += step) {
      if (skip && Math.abs(y / skip - Math.round(y / skip)) < 1e-6) continue;
      const sy = Math.round(worldToScreen(v, { x: 0, y }).y) + 0.5;
      ctx.moveTo(0, sy);
      ctx.lineTo(v.width, sy);
    }
    ctx.strokeStyle = style;
    ctx.lineWidth = 1;
    ctx.stroke();
  };
  lines(minor, theme.gridMinor, major);
  lines(major, theme.gridMajor);

  // Axes.
  const o = worldToScreen(v, { x: 0, y: 0 });
  ctx.beginPath();
  ctx.moveTo(Math.round(o.x) + 0.5, 0);
  ctx.lineTo(Math.round(o.x) + 0.5, v.height);
  ctx.moveTo(0, Math.round(o.y) + 0.5);
  ctx.lineTo(v.width, Math.round(o.y) + 0.5);
  ctx.strokeStyle = theme.gridAxis;
  ctx.stroke();

  if (opts.labels === false) return;
  ctx.font = `10px ${theme.font}`;
  ctx.fillStyle = theme.gridLabel;
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  const x0 = Math.ceil(box.minX / major) * major;
  for (let x = x0; x <= box.maxX; x += major) {
    const sx = worldToScreen(v, { x, y: 0 }).x;
    if (sx < 30) continue;
    ctx.fillText(formatMetres(x, major), sx + 3, v.height - 4);
  }
  const y0 = Math.ceil(box.minY / major) * major;
  ctx.textBaseline = "top";
  for (let y = y0; y <= box.maxY; y += major) {
    const sy = worldToScreen(v, { x: 0, y }).y;
    if (sy > v.height - 24) continue;
    ctx.fillText(formatMetres(y, major), 4, sy + 3);
  }
  // Scale chip.
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`grid ${formatMetres(minor, minor)} m`, v.width - 8, v.height - 4);
}
