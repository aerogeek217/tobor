// A question with a few answers, asked in the app's own dialog (rendered by
// components/AskDialog.tsx, which looks like the "unsaved changes" one):
// reset a brain, discard a body search, replace a brain, save a changed body,
// delete a robot. `ask` resolves to the key of the answer, or null for the
// way out (Cancel, Escape, a click beside the dialog).
import { create } from "zustand";

export type AskTone = "plain" | "primary" | "danger";

export interface AskChoice {
  key: string;
  label: string;
  tone?: AskTone;
}

export interface Question {
  title: string;
  /** Short lines under the title: what goes, what stays. */
  lines?: string[];
  choices: AskChoice[];
  /** The way out's label; "Cancel" when not given. */
  cancel?: string;
}

interface AskState {
  question: Question | null;
  answer: ((key: string | null) => void) | null;
}

export const useAsk = create<AskState>()(() => ({ question: null, answer: null }));

/** Ask, and wait for the answer (a question still open is answered with the way out first). */
export function ask(q: Question): Promise<string | null> {
  useAsk.getState().answer?.(null);
  return new Promise((resolve) => {
    useAsk.setState({
      question: q,
      answer: (key) => {
        useAsk.setState({ question: null, answer: null });
        resolve(key);
      },
    });
  });
}

/** Answer the open question (the dialog's buttons; null = the way out). */
export function answerAsk(key: string | null): void {
  useAsk.getState().answer?.(key);
}
