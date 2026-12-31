import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./fonts.css";
import "./styles.css";
import "./look.css";
import "./views.css";
import { App } from "./App";

if (import.meta.env.DEV) {
  // Handy for poking at state from the dev-tools console.
  void Promise.all([import("./state/appStore"), import("./state/robotStore"), import("./state/courseStore")]).then(
    ([a, r, c]) => Object.assign(window, { __tobor: { app: a.useApp, robot: r.useRobotEditor, course: c.useCourseEditor, ws: a.ws } }),
  );
}

const start = () =>
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );

// Charts and other canvases draw their text once, so their typeface has to be
// there first. It comes from Tobor itself and takes milliseconds; if it does
// not come, the page starts without it.
void Promise.race([
  document.fonts.load('10px "IBM Plex Mono"').catch(() => []),
  new Promise((done) => setTimeout(done, 1000)),
]).then(start);
