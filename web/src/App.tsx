import { lazy, Suspense } from "react";
import { NavLink, Route, Routes } from "react-router";
import { Loading } from "./components/ui";
import { RunsPage } from "./pages/RunsPage";
import { UploadPage } from "./pages/UploadPage";

// Chart-heavy pages load on demand (keeps ECharts out of the first bundle).
const RunPage = lazy(() => import("./pages/RunPage").then((m) => ({ default: m.RunPage })));
const ComparePage = lazy(() =>
  import("./pages/ComparePage").then((m) => ({ default: m.ComparePage })),
);
const LineagePage = lazy(() =>
  import("./pages/LineagePage").then((m) => ({ default: m.LineagePage })),
);
const TrainingPage = lazy(() =>
  import("./pages/TrainingPage").then((m) => ({ default: m.TrainingPage })),
);

export function App() {
  return (
    <div className="app">
      <nav className="nav" aria-label="Main">
        <h1>Eval Playground</h1>
        <NavLink to="/" end>
          Runs
        </NavLink>
        <NavLink to="/compare">Compare</NavLink>
        <NavLink to="/lineage">Lineage</NavLink>
        <NavLink to="/training">Training</NavLink>
        <NavLink to="/upload">Upload traces</NavLink>
      </nav>
      <main>
        <Suspense fallback={<Loading />}>
          <Routes>
            <Route path="/" element={<RunsPage />} />
            <Route path="/runs/:runId" element={<RunPage />} />
            <Route path="/compare" element={<ComparePage />} />
            <Route path="/lineage" element={<LineagePage />} />
            <Route path="/training" element={<TrainingPage />} />
            <Route path="/training/:runId" element={<TrainingPage />} />
            <Route path="/upload" element={<UploadPage />} />
            <Route path="*" element={<p>Not found.</p>} />
          </Routes>
        </Suspense>
      </main>
    </div>
  );
}
