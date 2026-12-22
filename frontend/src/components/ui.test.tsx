import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard, StatCard } from "./ui";

describe("shared ui primitives", () => {
  it("renders StatCard and EmotionBadge with percentage", () => {
    render(
      <div>
        <StatCard label="Macro F1" value="81.2%" sub="MELD benchmark" />
        <EmotionBadge emotion="happy" confidence={0.912} />
      </div>
    );
    expect(screen.getByText("Macro F1")).toBeInTheDocument();
    expect(screen.getByText("81.2%")).toBeInTheDocument();
    expect(screen.getByText("happy")).toBeInTheDocument();
    expect(screen.getByText("91.2%")).toBeInTheDocument();
  });

  it("renders SectionCard, LoadingState, EmptyState, and ErrorBanner", () => {
    render(
      <SectionCard title="Panel Title" subtitle="Panel subtitle">
        <LoadingState label="Evaluating..." />
        <EmptyState title="No runs" description="Run benchmark first" />
        <ErrorBanner message="Network timeout" />
      </SectionCard>
    );
    expect(screen.getByText("Panel Title")).toBeInTheDocument();
    expect(screen.getByText("Evaluating...")).toBeInTheDocument();
    expect(screen.getByText("No runs")).toBeInTheDocument();
    expect(screen.getByText("Network timeout")).toBeInTheDocument();
  });
});
