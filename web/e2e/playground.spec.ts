import { expect, type Page, test } from "@playwright/test";

async function runIds(page: Page): Promise<{ base: string; tuned: string }> {
  const res = await page.request.get("/api/runs?kind=eval&status=succeeded&limit=200");
  const runs = (await res.json()) as { id: string; name: string }[];
  const find = (n: string) => runs.find((r) => r.name === n)?.id ?? "";
  return { base: find("demo-base"), tuned: find("demo-tuned") };
}

test("runs list shows seeded runs with accuracy", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("link", { name: "demo-base" })).toBeVisible();
  await expect(page.getByRole("link", { name: "demo-tuned" })).toBeVisible();
});

test("compare view pairs all 5,910 samples and virtualizes the table", async ({ page }) => {
  const { base, tuned } = await runIds(page);
  await page.goto(`/compare?a=${base}&b=${tuned}`);
  await expect(page.getByTestId("paired-count")).toHaveText("5,910");
  await expect(page.getByTestId("row-count")).toHaveText("5,910 rows");
  const rendered = await page.getByTestId("vtable-body").locator("button.vrow").count();
  expect(rendered).toBeGreaterThan(5);
  expect(rendered).toBeLessThan(100); // only the visible window is in the DOM

  await page.getByRole("button", { name: /^fixed/ }).click();
  const fixedText = await page.getByTestId("row-count").textContent();
  const fixed = Number((fixedText ?? "0").replace(/[^0-9]/g, ""));
  expect(fixed).toBeGreaterThan(0);
  expect(fixed).toBeLessThan(5910);

  await page.getByTestId("vtable-body").locator("button.vrow").first().click();
  const drawer = page.getByRole("complementary");
  await expect(drawer.getByText("Reference")).toBeVisible();
  await expect(drawer.getByTestId("completion")).toHaveCount(2);
  await page.keyboard.press("Escape");
  await expect(drawer).toHaveCount(0);
});

test("run page filters samples by failure kind", async ({ page }) => {
  const { base } = await runIds(page);
  await page.goto(`/runs/${base}`);
  await expect(page.getByText("All samples")).toBeVisible();
  await page.getByRole("button", { name: "wrong", exact: true }).click();
  const n = Number(
    ((await page.getByTestId("row-count").textContent()) ?? "0").replace(/[^0-9]/g, ""),
  );
  expect(n).toBeGreaterThan(1000);
  expect(n).toBeLessThan(3500);
});

test("training view renders curves and reward distribution", async ({ page }) => {
  await page.goto("/training");
  await page.getByRole("link", { name: "demo-grpo" }).click();
  await expect(
    page.getByRole("img", { name: "Group success distribution by step window" }),
  ).toBeVisible();
  await expect(page.getByRole("img", { name: "Rollout outcome mix by step" })).toBeVisible();
  await expect(page.getByRole("img", { name: "Mean reward" })).toBeVisible();
});

test("trace upload reports per-line errors and scores the rest", async ({ page }) => {
  await page.goto("/upload");
  const lines = [
    {
      sample_id: "fc_unseen-00001",
      messages: [
        { role: "user", content: "q" },
        {
          role: "assistant",
          content:
            '<tool_call>\n{"name": "lookup_1", "arguments": {"query": "item 1"}}\n</tool_call>',
        },
      ],
    },
    { sample_id: "nope", messages: [{ role: "assistant", content: "x" }] },
  ];
  await page.getByTestId("file-input").setInputFiles({
    name: "traces.jsonl",
    mimeType: "application/json",
    buffer: Buffer.from(lines.map((l) => JSON.stringify(l)).join("\n")),
  });
  await page.getByRole("button", { name: "Upload and score" }).click();
  const report = page.getByTestId("upload-report");
  await expect(report).toContainText("1 accepted, 1 rejected");
  await expect(report).toContainText("unknown sample_id");
  await report.getByRole("link", { name: "open the scoring run" }).click();
  await expect(page.getByText("succeeded")).toBeVisible({ timeout: 15_000 });
});

test("lineage view shows per-suite changes and the promotion gate", async ({ page }) => {
  const { base, tuned } = await runIds(page);
  await page.goto(`/lineage?runs=${base},${tuned}`);
  const matrix = page.getByTestId("lineage-matrix");
  await expect(matrix).toContainText("fc_unseen");
  await expect(matrix).toContainText("Promotion gate");
  await expect(matrix.getByText("pass")).toBeVisible();
});
