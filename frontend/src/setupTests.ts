import "@testing-library/jest-dom";

// Polyfill ResizeObserver for Recharts inside JSDOM
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

globalThis.ResizeObserver = ResizeObserverStub as unknown as typeof ResizeObserver;
