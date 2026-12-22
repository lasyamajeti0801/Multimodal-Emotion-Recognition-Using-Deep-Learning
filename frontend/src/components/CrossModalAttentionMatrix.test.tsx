import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CrossModalAttentionMatrix } from "./CrossModalAttentionMatrix";

describe("CrossModalAttentionMatrix edge cases", () => {
  it("returns null when matrix has fewer than 3 rows", () => {
    const { container } = render(<CrossModalAttentionMatrix matrix={[[0.5, 0.5, 0]]} />);
    expect(container.firstChild).toBeNull();
  });

  it("clamps out-of-range attention percentages cleanly", () => {
    render(
      <CrossModalAttentionMatrix
        matrix={[
          [1.2, -0.1, 0.3],
          [0.2, 0.8, 0.0],
          [0.1, 0.2, 0.7],
        ]}
      />
    );
    expect(screen.getByText("100%")).toBeInTheDocument();
    expect(screen.getAllByText("0%").length).toBeGreaterThanOrEqual(1);
  });
});
