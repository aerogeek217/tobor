// Canvas palette. Kept in sync with the CSS variables in styles.css.
export const theme = {
  bg: "#0f1215",
  gridMinor: "rgba(140, 180, 205, 0.055)",
  gridMajor: "rgba(140, 180, 205, 0.12)",
  gridAxis: "rgba(160, 200, 225, 0.28)",
  gridLabel: "rgba(160, 185, 200, 0.55)",

  ink: "#e6ecef",
  inkSoft: "#b9c6ce",
  muted: "#7d8c96",

  accent: "#ff8a3d",
  accentSoft: "rgba(255, 138, 61, 0.18)",
  cool: "#62c6e3",
  coolSoft: "rgba(98, 198, 227, 0.16)",
  danger: "#ff5468",
  dangerSoft: "rgba(255, 84, 104, 0.22)",
  warn: "#f2c14e",
  ok: "#6bd49a",

  partFill: "#1b252c",
  partFillCore: "#2a2119",
  partStroke: "#cdd8df",
  wheelFill: "#172026",

  groundFill: "#141b20",
  groundHatch: "rgba(140, 180, 205, 0.10)",
  groundLine: "#c4d0d8",
  freeLine: "#c4d0d8",

  font: '"IBM Plex Mono", ui-monospace, monospace',
};

/**
 * The friendly look of the arenas, pickers and course pictures (render/
 * friendly.ts and the `look: "friendly"` paths of drawCourse / drawMovers).
 * The editors keep the precise palette above.
 */
export const friendly = {
  /** Play's background, the card colour. */
  bg: "#151a1f",
  outline: "#0f1215",
  core: "#f2c14e",
  cool: "#62c6e3",
  foot: "#ff8a3d",
  fragile: "rgba(15, 18, 21, 0.55)",
  ray: "rgba(98, 198, 227, 0.55)",
  ground: "#1d2a33",
  groundTop: "#6bd49a",
  mover: "#3f9fba",
  pole: "#e6ecef",
  pennant: "#ff8a3d",
  start: "#7d8c96",
  ghost: "#62c6e3",
};
