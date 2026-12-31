// The licences of everything inside Tobor, as `licences.mjs` collected them at
// the last build. Part of the "How it works" card.
import { useEffect, useState } from "react";

export function Licences({ onBack }: { onBack(): void }) {
  const [text, setText] = useState("Loading…");
  useEffect(() => {
    let open = true;
    fetch("/licences/licences.txt")
      .then((r) => r.text())
      // The dev server answers with the page when the file isn't there.
      .then((t) => (t.startsWith("Tobor") ? t : Promise.reject(new Error("not the list"))))
      .catch(() => "Tobor couldn't load the licences. Close Tobor, open it again and give it another try.")
      .then((t) => open && setText(t));
    return () => {
      open = false;
    };
  }, []);
  return (
    <>
      <h2>Licences</h2>
      <p>Tobor is free to use, change and pass on. Other people wrote many of the parts inside it, and these are their licences.</p>
      <pre className="licences" tabIndex={0}>
        {text}
      </pre>
      <div className="hiw-foot">
        <span />
        <button className="btn" onClick={onBack}>
          Back
        </button>
      </div>
    </>
  );
}
