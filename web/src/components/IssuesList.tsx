import type { IssueTarget } from "../api/types";
import type { EditorIssue } from "../model/validate";
import { Icon } from "./icons";

export function targetLabel(t: IssueTarget): string {
  return "id" in t ? `${t.type} ${t.id}` : t.type;
}

export function IssuesList({ issues, onPick }: { issues: EditorIssue[]; onPick?(t: IssueTarget): void }) {
  if (issues.length === 0) {
    return (
      <div className="all-good">
        <span style={{ width: 14, height: 14, display: "inline-flex" }}>{Icon.check}</span>
        No problems found.
      </div>
    );
  }
  const sorted = [...issues].sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
  return (
    <div className="issues">
      {sorted.map((i, n) => (
        <button key={n} className={`issue ${i.severity}`} onClick={() => onPick?.(i.target)}>
          <span className="sev" />
          <span style={{ flex: 1 }}>
            {i.message}
            {i.hint && <span className="note" style={{ margin: 0 }}> (editor hint)</span>}
          </span>
          <span style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 2 }}>
            <span className="tgt">{targetLabel(i.target)}</span>
            {i.fromServer && <span className="src" title="Reported by the library when saving">on save</span>}
          </span>
        </button>
      ))}
    </div>
  );
}

export function issueCounts(issues: EditorIssue[]) {
  const errors = issues.filter((i) => i.severity === "error").length;
  return { errors, warnings: issues.length - errors };
}

export function IssueBadges({ issues }: { issues: EditorIssue[] }) {
  const { errors, warnings } = issueCounts(issues);
  return (
    <span style={{ display: "flex", gap: 4 }}>
      {errors > 0 && <span className="count-badge err">{errors}</span>}
      {warnings > 0 && <span className="count-badge warn">{warnings}</span>}
      {errors + warnings === 0 && <span className="count-badge">0</span>}
    </span>
  );
}
