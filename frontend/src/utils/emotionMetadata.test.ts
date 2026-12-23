import { describe, expect, it } from "vitest";
import { EMOTION_LABELS } from "../types/emotion";
import { EMOTION_METADATA } from "./emotionMetadata";

describe("EMOTION_METADATA", () => {
  it("covers all 7 canonical Ekman classes with non-empty cue summaries", () => {
    for (const label of EMOTION_LABELS) {
      const meta = EMOTION_METADATA[label];
      expect(meta).toBeDefined();
      expect(meta.cueSummary.length).toBeGreaterThan(15);
    }
  });
});
