import type { IoLabel, IoLayout } from "../../api/types";
import { useRobotEditor } from "../../state/robotStore";

const GROUP_ABBR: Record<string, string> = {
  core: "core",
  goal: "goal",
  clock: "clk",
  joint: "jnt",
  rangefinder: "ray",
  contact: "tch",
  motor: "mot",
};

function targetKey(l: IoLabel): string | null {
  if (l.target === null) return null;
  if (l.group === "joint" || l.group === "motor") return `joint:${l.target}`;
  return `sensor:${l.target}`;
}

function Row({ l, i, value, hl }: { l: IoLabel; i: number; value?: number; hl: boolean }) {
  const setSel = useRobotEditor((s) => s.setSelection);
  const key = targetKey(l);
  return (
    <div
      className={`io-row${hl ? " hl" : ""}`}
      style={{ cursor: key ? "pointer" : "default" }}
      onClick={() => key && setSel([key])}
      title={key ?? undefined}
    >
      <span className="ix">{i}</span>
      <span>
        <span className="grp">{GROUP_ABBR[l.group]}</span> {l.target !== null ? `${l.target}·` : ""}
        {l.name}
      </span>
      {value === undefined ? (
        <span />
      ) : (
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span className="io-bar">
            <i style={{ left: `${50 + Math.min(0, value) * 50}%`, width: `${Math.min(1, Math.abs(value)) * 50}%` }} />
          </span>
          <span className="val">{value.toFixed(2).padStart(5, " ")}</span>
        </span>
      )}
    </div>
  );
}

/**
 * The brain's inputs and outputs for this robot (io_layout port), optionally
 * with live values (test drive frames: observations then actions).
 */
export function BrainIoList({
  layout,
  observations,
  actions,
  highlight,
}: {
  layout: IoLayout;
  observations?: ArrayLike<number>;
  actions?: ArrayLike<number>;
  highlight?: ReadonlySet<string>;
}) {
  return (
    <div className="io-cols">
      <div>
        <div className="label" style={{ marginBottom: 4 }}>Inputs</div>
        <div className="io-list">
          {layout.inputs.map((l, i) => (
            <Row key={i} l={l} i={i} value={observations?.[i]} hl={!!highlight?.has(targetKey(l) ?? "")} />
          ))}
        </div>
      </div>
      <div>
        <div className="label" style={{ marginBottom: 4 }}>Outputs</div>
        <div className="io-list">
          {layout.outputs.length === 0 && <p className="note">No driven joints: add a servo or spin motor.</p>}
          {layout.outputs.map((l, i) => (
            <Row key={i} l={l} i={i} value={actions?.[i]} hl={!!highlight?.has(targetKey(l) ?? "")} />
          ))}
        </div>
      </div>
    </div>
  );
}

export function IoTotals({ layout }: { layout: IoLayout }) {
  return (
    <div className="io-total">
      <span className="big">
        {layout.inputs.length}
        <small>in</small>
      </span>
      <span className="big">
        {layout.outputs.length}
        <small>out</small>
      </span>
    </div>
  );
}
