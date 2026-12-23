import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { TextPage } from "./TextPage";

describe("TextPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("populates quick sample prompt and displays error banner on API failure", async () => {
    const fetchMock = vi.fn((_input: RequestInfo | URL, _init?: RequestInit) =>
      Promise.resolve(new Response(JSON.stringify({ detail: "Text model busy" }), { status: 500 }))
    );
    vi.stubGlobal("fetch", fetchMock);

    render(<TextPage onDataMutated={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Example 1" }));
    fireEvent.click(screen.getByRole("button", { name: "occlusion" }));
    const textarea = screen.getByPlaceholderText(/Enter an utterance/i) as HTMLTextAreaElement;
    expect(textarea.value).toContain("thrilled");

    fireEvent.click(screen.getByRole("button", { name: /Analyze Text Emotion/i }));
    await waitFor(() => {
      expect(screen.getByText("Text model busy")).toBeInTheDocument();
      const callInit = fetchMock.mock.calls[0]?.[1];
      const bodyStr = String(callInit?.body ?? "");
      expect(bodyStr).toContain('"xai_method":"occlusion"');
    });
  });
});
