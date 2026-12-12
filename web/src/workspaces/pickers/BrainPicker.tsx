// The brain picker: a robot's brains, newest first (date, generations, an
// "evolution" tag for a brain trained the earlier way, the standard-test score or "measure", and
// the training, paused and earlier-body states), with delete for a stopped
// one. On Train, the robot's body searches follow, and "all robots" lists
// every brain, including those of robots no longer in the library.
import { useState } from "react";
import type { RunSummary, SearchInfo } from "../../api/types";
import { useApp } from "../../state/appStore";
import { Icon } from "../../components/icons";
import { Tip } from "../../components/Tip";
import { BrainGlyph, Picker, PICK_ATTR } from "../../components/Picker";
import { benchmarkText, brainRow, BENCHMARK_COURSES, sessionsFor } from "../train/robotStatus";
import { learnerTag } from "../train/learnerWords";
import { ordinaryRuns, roundText, searchesFor } from "../train/searchModel";
import { useTrain, type TrainSync } from "../train/trainStore";
import { useSearch } from "../train/searchStore";
import { getSearchSync } from "../train/sync";

const BENCHMARK_TIP = "The standard test: the same 32 courses, sized to the robot and tried 5 times each, for every brain of every robot.";

/** The pill's words for a brain. */
export function brainLabel(r: RunSummary | null): string {
  return r ? `Generation ${r.generation}` : "No brain";
}

function Score({ r, sync }: { r: RunSummary; sync: TrainSync }) {
  const [busy, setBusy] = useState(false);
  const toast = useApp((s) => s.toast);
  if (benchmarkText(r.benchmark)) {
    const v = Math.max(0, Math.min(1, r.benchmark!)) * BENCHMARK_COURSES;
    return (
      <Tip text={BENCHMARK_TIP}>
        <span className="st-fig" tabIndex={0}>
          {v.toFixed(1)}
          <small>/{BENCHMARK_COURSES}</small>
        </span>
      </Tip>
    );
  }
  if (r.status !== "stopped" || r.last_checkpoint === null) return null;
  return (
    <Tip text={`Score this brain on the standard test. ${BENCHMARK_TIP}`}>
      <button
        type="button"
        className="chip-toggle"
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          const err = await sync.measureBenchmark(r.id);
          setBusy(false);
          if (err) toast(err, "error");
        }}
      >
        {busy ? "measuring…" : "measure"}
      </button>
    </Tip>
  );
}

function DeleteConfirm({ what, onDelete, onCancel }: { what: string; onDelete(): Promise<void>; onCancel(): void }) {
  return (
    <div className="pk-confirm">
      <span>Delete this {what}?</span>
      <button type="button" className="btn small danger-btn" autoFocus onClick={() => void onDelete()}>
        Delete
      </button>
      <button type="button" className="btn small ghost" onClick={onCancel}>
        Cancel
      </button>
    </div>
  );
}

function BrainRowItem({ r, on, showRobot, sync, onPick }: { r: RunSummary; on: boolean; showRobot: boolean; sync: TrainSync; onPick(): void }) {
  const [confirm, setConfirm] = useState(false);
  const toast = useApp((s) => s.toast);
  const b = brainRow(r);
  const learned = learnerTag(r.learner);
  const facts = [b.generations, b.tunedBody ? "tuned body" : null].filter(Boolean).join(" · ");
  return (
    <div className={`pk-row brain${on ? " on" : ""}`}>
      <button type="button" {...PICK_ATTR} className="pk-main" aria-current={on} onClick={onPick}>
        <span className="pk-two">
          <span className="pk-row-title">
            {b.state && <span className={`run-led ${r.status}`} />}
            {showRobot ? `${r.robot_name} · ${b.when}` : b.when}
            {b.state && <span className={`state-chip ${r.status}`}>{b.state}</span>}
          </span>
          <span className="pk-row-sub">
            {facts}
            {learned && (
              <Tip text={learned.tip}>
                <span className="learner-tag">{learned.text}</span>
              </Tip>
            )}
            {b.earlierBody && <span className="earlier-tag"> · earlier body</span>}
          </span>
        </span>
      </button>
      <span className="pk-side">
        <Score r={r} sync={sync} />
        {r.status === "stopped" && (
          <button type="button" className="icon-btn danger" aria-label="Delete this brain" title="Delete this brain" onClick={() => setConfirm(true)}>
            {Icon.trash}
          </button>
        )}
      </span>
      {confirm && (
        <DeleteConfirm
          what="brain"
          onCancel={() => setConfirm(false)}
          onDelete={async () => {
            const e = await sync.deleteRun(r.id);
            if (e) toast(e, "error");
            setConfirm(false);
          }}
        />
      )}
    </div>
  );
}

function SearchRowItem({ s, on, showRobot, onPick }: { s: SearchInfo; on: boolean; showRobot: boolean; onPick(): void }) {
  const [confirm, setConfirm] = useState(false);
  const toast = useApp((x) => x.toast);
  const active = s.status !== "stopped";
  const when = new Date(s.created_at * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  return (
    <div className={`pk-row brain${on ? " on" : ""}`}>
      <button type="button" {...PICK_ATTR} className="pk-main" aria-current={on} onClick={onPick}>
        <span className="pk-two">
          <span className="pk-row-title">
            {active && <span className={`run-led ${s.status}`} />}
            {showRobot ? `${s.robot_name} · ` : ""}Body search · {when}
            {active && <span className={`state-chip ${s.status}`}>{s.status === "running" ? "Searching now" : "Paused"}</span>}
          </span>
          <span className="pk-row-sub">
            {roundText(s)} · {s.living} bodies, each {active ? "training" : "with"} its own brain
          </span>
        </span>
      </button>
      <span className="pk-side">
        {!active && (
          <button type="button" className="icon-btn danger" aria-label="Delete this body search" title="Delete this body search with the brains of all its bodies. Bodies you saved stay." onClick={() => setConfirm(true)}>
            {Icon.trash}
          </button>
        )}
      </span>
      {confirm && (
        <DeleteConfirm
          what="body search"
          onCancel={() => setConfirm(false)}
          onDelete={async () => {
            const e = await getSearchSync().deleteSearch(s.id);
            if (e) toast(e, "error");
            setConfirm(false);
          }}
        />
      )}
    </div>
  );
}

export function BrainPicker({
  robotId,
  brain,
  searchId = null,
  sync,
  onPickBrain,
  onPickSearch,
}: {
  robotId: string | null;
  /** The brain shown (null: none). */
  brain: RunSummary | null;
  /** The body search shown instead of a brain (Train only). */
  searchId?: string | null;
  sync: TrainSync;
  onPickBrain(r: RunSummary): void;
  /** Given on Train: body searches are listed, and "all robots". */
  onPickSearch?(s: SearchInfo): void;
}) {
  const runs = useTrain((s) => s.runs);
  const searches = useSearch((s) => s.searches);
  const [all, setAll] = useState(false);
  const withSearches = !!onPickSearch;
  const everyone = withSearches && all;
  const brains = everyone ? ordinaryRuns(runs).slice().sort((a, b) => b.created_at - a.created_at) : robotId ? sessionsFor(robotId, runs) : [];
  const own = withSearches ? (everyone ? searches.slice().sort((a, b) => b.created_at - a.created_at) : robotId ? searchesFor(robotId, searches) : []) : [];
  const search = searchId ? searches.find((s) => s.id === searchId) : undefined;
  const label = search ? "Body search" : brainLabel(brain);
  return (
    <Picker label={`Brain: ${label}`} className="brain-pk" popClassName="brain-pop" button={<><BrainGlyph /><span className="pk-name">{label}</span></>}>
      {(close) => (
        <>
          <div className="pk-rows">
            {brains.map((r) => (
              <BrainRowItem
                key={r.id}
                r={r}
                on={!search && r.id === brain?.id}
                showRobot={everyone}
                sync={sync}
                onPick={() => {
                  onPickBrain(r);
                  close();
                }}
              />
            ))}
            {/* A robot whose only brains are inside its searches: no "No brains yet" over them. */}
            {brains.length === 0 && own.length === 0 && <p className="pk-empty">No brains yet.</p>}
            {own.length > 0 && <div className="pk-divider">body searches</div>}
            {own.map((s) => (
              <SearchRowItem
                key={s.id}
                s={s}
                on={s.id === searchId}
                showRobot={everyone}
                onPick={() => {
                  onPickSearch!(s);
                  close();
                }}
              />
            ))}
          </div>
          {withSearches && (
            <div className="pk-foot">
              <Tip text={all ? "Only this robot's brains" : "Every robot's brains, including robots no longer in the library"}>
                <button type="button" className={`chip-toggle${all ? " on" : ""}`} aria-pressed={all} onClick={() => setAll(!all)}>
                  all robots
                </button>
              </Tip>
            </div>
          )}
        </>
      )}
    </Picker>
  );
}
