// A short overview of the four steps. Shown once automatically on the first
// visit (dismissal remembered in localStorage) and from "How it works" in the
// top bar. Not a tour: one card, closed with a click or Escape.
import { useEffect, useState } from "react";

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
  { n: 1, title: "Robots", text: "Design a robot's body: bones, wheels, motorised joints and sensors. Test drive it with the keyboard." },
  { n: 2, title: "Courses", text: "Draw terrain with a start and a goal and save it. Saved courses can be practised on, or kept aside to test a robot." },
  { n: 3, title: "Train", text: "The robot practises until its brain works. Training makes a brain; every brain is saved, and you can train more brains." },
  { n: 4, title: "Run", text: "Send a trained robot down any course, including ones it has never practised on, and see how it does." },
];

export function HowItWorks({ onClose }: { onClose(): void }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="hiw-backdrop" onClick={onClose}>
      <div className="hiw" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="How Tobor works">
        <h2>How it works</h2>
        <p>Four steps, left to right in the top bar. A robot learns to walk or roll over terrain, then you try it on courses it has never seen.</p>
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
            A <b>brain</b> is a small neural network that reads the robot's sensors and drives its motors.
          </li>
          <li>
            Training improves it in <b>generations</b>. By default it learns <b>by evolution</b>: in each generation, many slightly different variations try the practice courses, and the ones that got further are blended into the next brain.
          </li>
          <li>
            It can instead learn <b>step by step</b>: one brain makes a set of attempts with small random nudges to its motors, then learns from what happened at every moment of them. You choose how it learns when you start a new brain.
          </li>
          <li>
            It practises on <b>generated terrain</b> (new every generation, harder as it improves) and on the saved courses you tick. Unticked saved courses are <b>held out</b> to test it.
          </li>
          <li>
            Every few generations the <b>best brain so far</b> is tested on new terrain it has never practised on. Doing well there means it has learned to move, not memorised its practice.
          </li>
          <li>
            Each test course is <b>tried several times</b> (5 by default): once exactly as it is, and the other times with slightly different motor strength, grip and sensor noise. The score is the share of tries that reached the goal, so luck on one attempt moves it less. A replay shows the first try.
          </li>
          <li>
            A <b>body search</b> looks for a better body as well as a brain. It keeps a few bodies alive, your design among them, each with its own brain. Every round each body trains a little, all are tested on the same courses, the worst are retired, and changed copies of the better ones take their places: a new bone, a part removed or split, a copied limb, a sensor added or removed, a part resized. Your design is never changed, so you can see what a different body is worth, and adopt one you like as a new robot that arrives trained.
          </li>
          <li>
            Training runs in the background on the server. The arena only ever shows a <b>replay</b>: one recorded attempt by a saved brain.
          </li>
        </ul>
        <div className="hiw-foot">
          <p className="note">The starter robots and courses are ready to use: try training the Rover first, it learns in seconds.</p>
          <button className="btn primary" onClick={onClose}>
            Got it
          </button>
        </div>
      </div>
    </div>
  );
}
