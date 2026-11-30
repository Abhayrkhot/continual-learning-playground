import { defineConfig, devices } from "@playwright/test";

// Runs against an already started API that serves the built app (see .github/workflows/ci.yml
// and scripts/e2e.sh); E2E_BASE_URL points at it.
export default defineConfig({
  testDir: "e2e",
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: process.env.E2E_BASE_URL ?? "http://localhost:8000", trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
