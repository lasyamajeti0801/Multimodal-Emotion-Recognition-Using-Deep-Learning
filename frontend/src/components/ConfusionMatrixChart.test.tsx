import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ConfusionMatrixChart } from "./ConfusionMatrixChart";

describe("ConfusionMatrixChart", () => {
  it("renders a 7x7 matrix with true and predicted emotion axes", () => {
    const mat = Array.from({ length: 7 }, (_, r) =>
      Array.from({ length: 7 }, (_, c) => (r === c ? 10 + r : 0))
    );
    render(<ConfusionMatrixChart matrix={mat} />);
    expect(screen.getByText("True \\ Pred")).toBeInTheDocument();
    expect(screen.getByText("happy")).toBeInTheDocument();
    expect(screen.getByText("13")).toBeInTheDocument();
  });
});
