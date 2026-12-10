import { describe, expect, it } from "vitest";
import { formatAccuracy, formatParams, formatSeconds } from "./format";

describe("format", () => {
  it("formats parameter counts the way Korean readers expect", () => {
    expect(formatParams(83_032)).toBe("8.3만 개");
    expect(formatParams(80_000)).toBe("8.0만 개");
    expect(formatParams(900)).toBe("900개");
  });

  it("formats accuracy and the game clock", () => {
    expect(formatAccuracy(0.864)).toBe("86.4%");
    expect(formatSeconds(18_400)).toBe("18.4");
  });
});
