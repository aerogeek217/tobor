// The server connection in the top bar, shown only while there is something
// to say: probing, local mode (with retry), a protocol mismatch, or a live
// socket that is not up. Connected and ready, it shows nothing.
import { selectServerReady, useApp, ws } from "../state/appStore";
import { Tip } from "./Tip";

export function ConnectionBadge() {
  const kind = useApp((s) => s.backendKind);
  const ready = useApp(selectServerReady);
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
  if (ready && !mismatch) return null;
  const text = mismatch ? "protocol mismatch" : `server · socket ${wsStatus}`;
  const tip = mismatch ?? `REST is up; live socket is ${wsStatus}.`;
  return (
    <Tip text={`${text}. ${tip}`}>
      <span className="conn local" tabIndex={0} aria-label={`${text}. ${tip}`}>
        <span className="led" />
        <span className="conn-text">{text}</span>
      </span>
    </Tip>
  );
}
