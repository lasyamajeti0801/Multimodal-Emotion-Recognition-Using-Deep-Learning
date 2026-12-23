import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { RealtimePage } from "./RealtimePage";

describe("RealtimePage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders idle state and surfaces camera permission error cleanly", async () => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn(() => Promise.reject(new Error("Permission denied"))),
      },
    });

    render(<RealtimePage onDataMutated={() => {}} />);
    expect(screen.getByText(/Awaiting live stream frames/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Start Real-Time Stream/i }));
    await waitFor(() => {
      expect(screen.getByText(/Permission denied/i)).toBeInTheDocument();
    });
  });
});
