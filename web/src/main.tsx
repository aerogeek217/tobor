import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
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

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
