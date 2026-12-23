import { describe, expect, it } from "vitest";
import { capitalizeLabel, formatConfidencePct, formatLatencyMs } from "./formatters";

describe("formatters", () => {
  it("formats confidence percentages cleanly within [0, 1]", () => {
    expect(formatConfidencePct(0.8456)).toBe("84.6%");
    expect(formatConfidencePct(1.5)).toBe("100.0%");
    expect(formatConfidencePct(undefined)).toBe("0.0%");
  });

  it("formats milliseconds and seconds and capitalizes labels", () => {
    expect(formatLatencyMs(42.34)).toBe("42.3 ms");
    expect(formatLatencyMs(1450)).toBe("1.45 s");
    expect(capitalizeLabel("happy")).toBe("Happy");
  });
});
