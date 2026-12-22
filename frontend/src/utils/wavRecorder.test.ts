import { describe, expect, it, vi } from "vitest";
import { WavMicRecorder } from "./wavRecorder";

describe("WavMicRecorder", () => {
  it("propagates microphone permission error cleanly", async () => {
    Object.defineProperty(globalThis.navigator, "mediaDevices", {
      value: { getUserMedia: vi.fn().mockRejectedValue(new Error("Permission denied")) },
      configurable: true,
    });
    const rec = new WavMicRecorder();
    await expect(rec.start()).rejects.toThrow("Permission denied");
  });

  it("produces valid RIFF WAV header when stopped after empty capture", async () => {
    const rec = new WavMicRecorder();
    const blob = await rec.stop();
    expect(blob.type).toBe("audio/wav");
    expect(blob.size).toBeGreaterThanOrEqual(44);
  });
});
