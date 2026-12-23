import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "./client";

describe("api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("surfaces JSON detail on failed HTTP responses", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        json: async () => ({ detail: "Text cannot be blank" }),
      })
    );
    await expect(api.predictText("")).rejects.toThrow("Text cannot be blank");
  });

  it("falls back to status code error when body is non-JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 503,
        json: async () => {
          throw new Error("invalid json");
        },
      })
    );
    await expect(api.getHealth()).rejects.toThrow("Request failed (503)");
  });
});
