import { Suspense, lazy, useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Camera,
  FileText,
  FlaskConical,
  GitCompare,
  GitMerge,
  History,
  Image as ImageIcon,
  Menu,
  Mic,
  Moon,
  Sun,
  X,
} from "lucide-react";
import { api } from "./api/client";
import { ErrorBanner, LoadingState } from "./components/ui";
import type {
  BenchmarkResponse,
  DatasetInfo,
  HealthStatus,
  OverviewAnalytics,
} from "./types/emotion";

const OverviewPage = lazy(() =>
  import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage }))
);
const RealtimePage = lazy(() =>
  import("./pages/RealtimePage").then((m) => ({ default: m.RealtimePage }))
);
const FacialPage = lazy(() =>
  import("./pages/FacialPage").then((m) => ({ default: m.FacialPage }))
);
const SpeechPage = lazy(() =>
  import("./pages/SpeechPage").then((m) => ({ default: m.SpeechPage }))
);
const TextPage = lazy(() => import("./pages/TextPage").then((m) => ({ default: m.TextPage })));
const MultimodalPage = lazy(() =>
  import("./pages/MultimodalPage").then((m) => ({ default: m.MultimodalPage }))
);
const AnalyticsPage = lazy(() =>
  import("./pages/AnalyticsPage").then((m) => ({ default: m.AnalyticsPage }))
);
const ComparisonAndResearchPage = lazy(() =>
  import("./pages/ComparisonAndResearchPage").then((m) => ({
    default: m.ComparisonAndResearchPage,
  }))
);
const HistoryPage = lazy(() =>
  import("./pages/HistoryPage").then((m) => ({ default: m.HistoryPage }))
);

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "realtime", label: "Real-Time Studio", icon: Camera },
  { id: "facial", label: "Image Analysis", icon: ImageIcon },
  { id: "speech", label: "Audio Analysis", icon: Mic },
  { id: "text", label: "Text Analysis", icon: FileText },
  { id: "multimodal", label: "Multimodal Fusion", icon: GitMerge },
  { id: "analytics", label: "Model Analytics", icon: BarChart3 },
  { id: "comparison", label: "Model Comparison", icon: GitCompare },
  { id: "research", label: "Research Results", icon: FlaskConical },
  { id: "history", label: "Prediction History", icon: History },
] as const;

export function App() {
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem("mer_theme");
      if (saved === "dark") return true;
      if (saved === "light") return false;
      return window.matchMedia?.("(prefers-color-scheme: dark)")?.matches ?? false;
    } catch {
      return false;
    }
  });
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [overview, setOverview] = useState<OverviewAnalytics | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [bannerError, setBannerError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    try {
      window.localStorage.setItem("mer_theme", darkMode ? "dark" : "light");
    } catch {
      // ignore storage restrictions
    }
  }, [darkMode]);

  const refreshGlobalData = async () => {
    try {
      const [h, ov, bm, ds] = await Promise.all([
        api.getHealth(),
        api.getOverviewAnalytics(),
        api.getBenchmarks(),
        api.getDatasets(),
      ]);
      setHealth(h);
      setOverview(ov);
      setBenchmarks(bm);
      setDatasets(ds.datasets);
      setBannerError(null);
    } catch (err) {
      setBannerError(
        err instanceof Error
          ? `Backend API unreachable (${err.message}). Start FastAPI on port 8000.`
          : "Backend API unreachable."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refreshGlobalData();
  }, []);

  const currentTitle = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? "Overview";

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 w-64 transform border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 transition-transform lg:static lg:translate-x-0 ${
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-14 items-center justify-between border-b border-slate-200 dark:border-slate-800 px-4">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-600 text-xs font-bold text-white">
              MER
            </div>
            <div>
              <div className="text-xs font-bold tracking-tight">Emotion Research Lab</div>
              <div className="text-[10px] text-slate-500">Multimodal Deep Learning</div>
            </div>
          </div>
          <button
            className="lg:hidden p-1 text-slate-500"
            onClick={() => setMobileMenuOpen(false)}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? "bg-sky-500/10 text-sky-600 dark:text-sky-400"
                    : "text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800/70"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-slate-900/90 backdrop-blur px-4 lg:px-6">
          <div className="flex items-center gap-3">
            <button
              className="lg:hidden rounded-lg border border-slate-200 dark:border-slate-800 p-1.5"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <h1 className="text-sm font-semibold">{currentTitle}</h1>
          </div>

          <div className="flex items-center gap-3">
            <span
              className={`hidden sm:inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                health?.status === "ok"
                  ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                  : "bg-amber-500/10 text-amber-600"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health?.status === "ok" ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              {health?.status === "ok" ? "API & DB Online" : "Connecting..."}
            </span>
            <button
              onClick={() => setDarkMode((d) => !d)}
              aria-label="Toggle theme"
              className="rounded-lg border border-slate-200 dark:border-slate-800 p-1.5 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 space-y-5 max-w-7xl w-full mx-auto">
          {bannerError && <ErrorBanner message={bannerError} />}

          <Suspense fallback={<LoadingState label="Loading dashboard view..." />}>
            {activeTab === "overview" && (
              <OverviewPage
                health={health}
                overview={overview}
                loading={loading}
                onNavigate={setActiveTab}
              />
            )}
            {activeTab === "realtime" && (
              <RealtimePage onDataMutated={() => void refreshGlobalData()} />
            )}
            {activeTab === "facial" && (
              <FacialPage onDataMutated={() => void refreshGlobalData()} />
            )}
            {activeTab === "speech" && (
              <SpeechPage onDataMutated={() => void refreshGlobalData()} />
            )}
            {activeTab === "text" && <TextPage onDataMutated={() => void refreshGlobalData()} />}
            {activeTab === "multimodal" && (
              <MultimodalPage onDataMutated={() => void refreshGlobalData()} />
            )}
            {activeTab === "analytics" && (
              <AnalyticsPage benchmarks={benchmarks} loading={loading} />
            )}
            {activeTab === "comparison" && (
              <ComparisonAndResearchPage
                mode="comparison"
                benchmarks={benchmarks}
                datasets={datasets}
                loading={loading}
              />
            )}
            {activeTab === "research" && (
              <ComparisonAndResearchPage
                mode="research"
                benchmarks={benchmarks}
                datasets={datasets}
                loading={loading}
              />
            )}
            {activeTab === "history" && (
              <HistoryPage onDataMutated={() => void refreshGlobalData()} />
            )}
          </Suspense>
        </main>
      </div>
    </div>
  );
}

export default App;
