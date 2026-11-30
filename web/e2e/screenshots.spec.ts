import { test } from "@playwright/test";

// Not a test: captures README screenshots when SCREENSHOTS=1 (docs/screenshots/).
test.skip(!process.env.SCREENSHOTS, "set SCREENSHOTS=1 to capture");

test("capture", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const runs = (await (await page.request.get("/api/runs?limit=200")).json()) as {
    id: string;
    name: string;
    kind: string;
  }[];
  const id = (n: string) => runs.find((r) => r.name === n)?.id ?? "";
  const shots: [string, string][] = [
    ["runs", "/"],
    ["run", `/runs/${id(process.env.SHOT_RUN ?? "demo-base")}`],
    [
      "compare",
      `/compare?a=${id(process.env.SHOT_A ?? "demo-base")}&b=${id(process.env.SHOT_B ?? "demo-tuned")}`,
    ],
    ["training", `/training/${id(process.env.SHOT_TRAIN ?? "demo-grpo")}`],
  ];
  for (const [name, url] of shots) {
    await page.goto(url);
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `screenshots/${name}.png`, fullPage: name !== "compare" });
  }
});
