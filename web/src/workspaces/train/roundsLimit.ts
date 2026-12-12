// "Stop after N more rounds": a field of Lab's Body search panel that the top
// row's "Train more" uses when it resumes the search. Kept here so both see
// it; it belongs to one search (another search starts with it empty) and is
// not remembered between visits.
import { create } from "zustand";
import { readRoundsLimit, type RoundsLimit } from "./trainingGroupModel";

interface RoundsState {
  /** The search the text belongs to. */
  searchId: string | null;
  /** What was typed, as typed. */
  text: string;
  set(searchId: string, text: string): void;
}

export const useRoundsLimit = create<RoundsState>()((set) => ({
  searchId: null,
  text: "",
  set: (searchId, text) => set({ searchId, text }),
}));

/** The text of the field for `searchId` (empty for another search). */
export const roundsTextFor = (s: Pick<RoundsState, "searchId" | "text">, searchId: string | null): string => (searchId !== null && s.searchId === searchId ? s.text : "");

/** The field's text for a search, and its limit. */
export function useRoundsFor(searchId: string | null): { text: string; limit: RoundsLimit } {
  const text = useRoundsLimit((s) => roundsTextFor(s, searchId));
  return { text, limit: readRoundsLimit(text) };
}
