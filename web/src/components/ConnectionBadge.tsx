// The server connection in the top bar: probing, local mode (with retry), or
// the server with its thread count. Its tooltip says what that means.
import { selectServerReady, useApp, ws } from "../state/appStore";
import { Tip } from "./Tip";

export function ConnectionBadge() {
  const kind = useApp((s) => s.backendKind);
  const ready = useApp(selectServerReady);
  const hello = useApp((s) => s.hello);
  const wsStatus = useApp((s) => s.wsStatus);
  const mismatch = useApp((s) => s.versionMismatch);
  const reprobe = useApp((s) => s.reprobe);
  if (kind === "probing") {
    return (
      <span className="conn probing">
        <span className="led" />
        <span className="conn-text">connecting…</span>
      </span>
    );
  }
  if (kind === "local") {
    return (
      <span
        className="conn local"
        title="The Tobor server is not reachable. The library is stored in this browser (localStorage). Test drive, course generation, training and watching brains need the server: run `cargo run --release -p tobor-server`."
      >
        <span className="led" />
        <span className="conn-text">local mode · browser storage</span>
        <button
          type="button"
          onClick={() => {
            ws.retryNow();
            void reprobe();
          }}
        >
          retry
        </button>
      </span>
    );
  }
  const text = mismatch ? "protocol mismatch" : ready ? `server · ${hello?.threads ?? "?"} threads` : `server · socket ${wsStatus}`;
  const tip = mismatch ?? (ready ? "Library, playground and training on the Tobor server." : `REST is up; live socket is ${wsStatus}.`);
  return (
    <Tip text={`${text}. ${tip}`}>
      <span className={`conn ${ready ? "server" : "local"}`} tabIndex={0} aria-label={`${text}. ${tip}`}>
        <span className="led" />
        <span className="conn-text">{text}</span>
      </span>
    </Tip>
  );
}
