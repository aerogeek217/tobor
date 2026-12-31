import { describe, expect, it } from "vitest";
// @ts-expect-error a plain script without types
import { isFine } from "../licences.mjs";

describe("which licences let Tobor be passed on", () => {
  it("one of several is enough, all of several are needed", () => {
    for (const yes of ["MIT", "MIT OR Apache-2.0", "MIT/Apache-2.0", "GPL-3.0 OR MIT", "(MIT OR Apache-2.0) AND Unicode-3.0", "Apache-2.0 OR BSL-1.0", "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT"]) {
      expect(isFine(yes), yes).toBe(true);
    }
    for (const no of ["", "GPL-3.0", "MIT AND GPL-3.0", "(MIT OR GPL-3.0) AND LGPL-2.1", "Proprietary", "GPL-2.0 WITH Classpath-exception-2.0", "MIT WITH strings", "(MIT", "SEE LICENSE IN LICENSE"]) {
      expect(isFine(no), no).toBe(false);
    }
  });
});
