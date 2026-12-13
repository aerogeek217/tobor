// Hand-drawn 20×20 stroke icons for the tool rails and buttons.
import type { ReactElement } from "react";

const P = (d: ReactElement) => (
  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round">
    {d}
  </svg>
);

export const Icon = {
  select: P(<path d="M5 3.5l10 6.2-4.6 1.1-2 4.4z" />),
  bone: P(
    <>
      <rect x="2.6" y="7.6" width="14.8" height="4.8" rx="2.4" transform="rotate(-30 10 10)" />
      <circle cx="5.2" cy="13" r="0.8" fill="currentColor" />
    </>,
  ),
  wheel: P(
    <>
      <circle cx="10" cy="10" r="6.5" />
      <circle cx="10" cy="10" r="1.4" />
      <path d="M10 10l4.6-4.6" />
    </>,
  ),
  joint: P(
    <>
      <path d="M3 15l7-5 7 5" />
      <circle cx="10" cy="10" r="2.6" fill="var(--panel)" />
      <circle cx="10" cy="10" r="0.9" fill="currentColor" />
    </>,
  ),
  sensor: P(
    <>
      <path d="M4 12l3-2-3-2z" fill="currentColor" />
      <path d="M8 10h9" strokeDasharray="2 2" />
      <path d="M14.5 6.5a5 5 0 010 7" />
    </>,
  ),
  draw: P(<path d="M2.5 14c2-4 3.5-6 5-4.5s2 3 4 1 3-5.5 6-6" />),
  line: P(
    <>
      <path d="M3 14l5-6 4 3 5-6" />
      <circle cx="3" cy="14" r="1.2" fill="currentColor" />
      <circle cx="8" cy="8" r="1.2" fill="currentColor" />
      <circle cx="12" cy="11" r="1.2" fill="currentColor" />
      <circle cx="17" cy="5" r="1.2" fill="currentColor" />
    </>,
  ),
  edit: P(
    <>
      <path d="M3 15l6-8 8 5" />
      <rect x="7.4" y="5.4" width="3.2" height="3.2" fill="var(--panel)" />
    </>,
  ),
  erase: P(
    <>
      <path d="M8 16h9" />
      <path d="M3.5 12.5l7-7a1.6 1.6 0 012.2 0l2.8 2.8a1.6 1.6 0 010 2.2L10 16H7z" />
      <path d="M7 9l4 4" />
    </>,
  ),
  stamp: P(
    <>
      <path d="M2.5 15.5h4v-3h3v-3h3v-3h5" />
    </>,
  ),
  start: P(
    <>
      <path d="M5 17V3" />
      <path d="M5 3.5l9 3-9 3" fill="currentColor" />
    </>,
  ),
  goal: P(
    <>
      <path d="M5 17V3" />
      <path d="M5 3h10v7H5" />
      <path d="M8.3 3v7M11.6 3v7M5 6.5h10" strokeWidth={1} />
    </>,
  ),
  mover: P(
    <>
      <rect x="4.5" y="9" width="11" height="3.6" rx="1.8" />
      <path d="M2 6.5h4M14 6.5h4M3.5 5l-1.5 1.5L3.5 8M16.5 5l1.5 1.5L16.5 8" />
      <path d="M10 12.6V17M7.5 17h5" />
    </>,
  ),
  undo: P(<path d="M7 5L3.5 8.5 7 12M4 8.5h8a4 4 0 010 8H9" />),
  redo: P(<path d="M13 5l3.5 3.5L13 12M16 8.5H8a4 4 0 000 8h3" />),
  fit: P(<path d="M3 7V3h4M13 3h4v4M17 13v4h-4M7 17H3v-4" />),
  plus: P(<path d="M10 4v12M4 10h12" />),
  copy: P(
    <>
      <rect x="6.5" y="6.5" width="10" height="10" rx="1.5" />
      <path d="M13.5 6.5v-2a1.5 1.5 0 00-1.5-1.5H5A1.5 1.5 0 003.5 4.5V12A1.5 1.5 0 005 13.5h1.5" />
    </>,
  ),
  trash: P(<path d="M4 6h12M8 6V4h4v2M6 6l.8 10h6.4L14 6" />),
  rename: P(<path d="M3 17h4L16.5 7.5a2 2 0 00-3-3L4 14z" />),
  save: P(
    <>
      <path d="M4 3h9.5L17 6.5V17H4z" />
      <path d="M7 3v4h6V3M7 17v-5h7v5" />
    </>,
  ),
  mirror: P(
    <>
      <path d="M10 2.5v15" strokeDasharray="2 2" />
      <path d="M7.5 5L3 14h4.5zM12.5 5L17 14h-4.5z" />
    </>,
  ),
  play: P(<path d="M6 4l10 6-10 6z" fill="currentColor" />),
  stop: P(<rect x="5" y="5" width="10" height="10" rx="1.5" fill="currentColor" />),
  reset: P(<path d="M4 10a6 6 0 106-6H7M7 1.5L4.5 4 7 6.5" />),
  dice: P(
    <>
      <rect x="3.5" y="3.5" width="13" height="13" rx="3" />
      <circle cx="7.3" cy="7.3" r="1" fill="currentColor" />
      <circle cx="12.7" cy="12.7" r="1" fill="currentColor" />
      <circle cx="10" cy="10" r="1" fill="currentColor" />
    </>,
  ),
  chevron: P(<path d="M7 5l5 5-5 5" />),
  library: P(
    <>
      <path d="M3.5 3.5h3v13h-3zM8.5 3.5h3v13h-3z" />
      <path d="M13.5 4.4l2.9-.8 3 12.6-2.9.8z" transform="translate(-1.6 0)" />
    </>,
  ),
  check: P(<path d="M4 10.5l3.5 3.5L16 6" />),
  gear: P(
    <>
      <circle cx="10" cy="10" r="5.6" />
      <circle cx="10" cy="10" r="2" />
      <path d="M15.6 10H17.6M14 14l1.4 1.4M10 15.6v2M6 14l-1.4 1.4M4.4 10H2.4M6 6L4.6 4.6M10 4.4v-2M14 6l1.4-1.4" strokeWidth={2.2} />
    </>,
  ),
  /** A family tree, read left to right like Lab's: one body and the two made from it. */
  tree: P(
    <>
      <path d="M6.2 10c3.5 0 3.5-5 7-5M6.2 10c3.5 0 3.5 5 7 5" />
      <circle cx="4.2" cy="10" r="2" />
      <circle cx="15.3" cy="5" r="2" />
      <circle cx="15.3" cy="15" r="2" />
    </>,
  ),
};

/** The Tobor mark: a capsule body on two wheels, accent outline. */
export function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 32">
      <rect x="1" y="1" width="30" height="30" rx="8" fill="#151b20" stroke="#2b363e" />
      <rect x="7" y="9" width="18" height="9" rx="4.5" fill="none" stroke="#ff8a3d" strokeWidth="2.4" />
      <circle cx="10.5" cy="22" r="3.2" fill="#dfe7ec" />
      <circle cx="21.5" cy="22" r="3.2" fill="#dfe7ec" />
      <path d="M22 13.5h7" stroke="#62c6e3" strokeWidth="1.4" strokeDasharray="1.6 1.6" />
    </svg>
  );
}
