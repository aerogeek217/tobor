// A short overview of the screen and the editors. Shown once automatically on the first
// visit (dismissal remembered in localStorage) and from "How it works" in the
// top bar. Not a tour: one card, closed with a click or Escape. The licences are
// behind it, because there is no better place for them.
import { useEffect, useState } from "react";
import { Licences } from "./Licences";

const KEY = "tobor.howItWorksSeen";

function seen(): boolean {
  try {
    return globalThis.localStorage?.getItem(KEY) === "1";
  } catch {
    return true;
  }
}

export function useHowItWorks() {
  const [open, setOpen] = useState(() => !seen());
  return {
    open,
    show: () => setOpen(true),
    hide: () => {
      try {
        globalThis.localStorage?.setItem(KEY, "1");
      } catch {
        /* private mode: just close */
      }
      setOpen(false);
    },
  };
}

export const STEPS: Array<{ n: number; title: string; text: string }> = [
  { n: 1, title: "Train", text: "Pick a robot and press Train in the top bar. Its one brain is saved as it learns." },
  { n: 2, title: "Watch", text: "Watch any saved brain on any course, even while it trains." },
  { n: 3, title: "Edit", text: "The pencil opens a robot or course in its editor; New makes one." },
];

export function HowItWorks({ onClose }: { onClose(): void }) {
  const [licences, setLicences] = useState(false);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="hiw-backdrop" onClick={onClose}>
      <div className="hiw" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="How Tobor works">
        {licences ? (
          <Licences onBack={() => setLicences(false)} />
        ) : (
          <>
            <h2>How it works</h2>
            <p>A robot learns to walk or roll over terrain; then you try it on courses it has never seen.</p>
            <div className="hiw-steps">
              {STEPS.map((s) => (
                <div key={s.n} className="hiw-step">
                  <span className="step-num">{s.n}</span>
                  <div>
                    <b>{s.title}</b>
                    <p>{s.text}</p>
                  </div>
                </div>
              ))}
            </div>
            <h3 className="hiw-sub">How training works</h3>
            <ul className="hiw-list">
              <li>
                A <b>brain</b> is a small neural network: sensors in, motors out.
              </li>
              <li>
                It improves in <b>generations</b>: each one it makes a set of attempts, then learns from every moment of them. "Brain 120" is the brain after 120 of them.
              </li>
              <li>
                Every few generations the best brain is tested on <b>test courses</b> it never trains on.
              </li>
              <li>
                Each test course is <b>tried several times</b>, each a little different.
              </li>
              <li>
                Together this is the robot's <b>evolution</b>. With <b>Body search</b> on (the switch in the top bar), it also tries changed copies of the body, each with its own brain, and keeps the better ones.
              </li>
              <li>
                The arena shows <b>one recorded attempt</b> by a saved brain.
              </li>
              <li>
                <b>Play</b> only plays; <b>Lab</b> shows every number. Train, Body search, Settings and Reset brain are in the top row's training section.
              </li>
            </ul>
            <div className="hiw-foot">
              <p className="note">The starter robots and courses are ready to use: try training the Rover first, it learns in seconds.</p>
              <button className="btn ghost" onClick={() => setLicences(true)}>
                Licences
              </button>
              <button className="btn primary" onClick={onClose}>
                Got it
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
