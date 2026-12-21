import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";

const base = process.env.CAD_DEMO_URL || "http://127.0.0.1:8017/";
const channel = process.env.CAD_BROWSER || undefined;

async function launchBrowser() {
  const args = ["--enable-unsafe-swiftshader"];
  try {
    return await chromium.launch({ channel, args });
  } catch (error) {
    // A developer may have Chrome installed without Playwright's bundled browser.
    if (channel || !error.message.includes("Executable doesn't exist"))
      throw error;
    return chromium.launch({ channel: "chrome", args });
  }
}

test("CADFind demo search, ranking controls and diagram", async (t) => {
  const browser = await launchBrowser();
  t.after(() => browser.close());
  const page = await browser.newPage({
    viewport: { width: 1440, height: 920 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  const runSearch = async (trigger) => {
    const next = page.waitForResponse((r) =>
      r.url().endsWith("/search/upload"),
    );
    await trigger();
    const response = await next;
    assert.equal(response.status(), 200);
    const data = await response.json();
    await page.locator(".result").first().waitFor();
    assert.equal(await page.locator(".result").count(), data.results.length);
    return data;
  };
  const initial = await runSearch(() => page.goto(base));
  assert.equal(initial.query_model_id, "FL-101");
  assert.equal(initial.query.genus, 9);
  assert.equal(initial.results[0].model_id, "FL-101");

  await click("Параметры поиска");
  await page.getByLabel("Исключить исходную деталь").check();
  await page.getByLabel("Столько же сквозных проходов").check();
  await click("Настроить веса признаков");
  const dialog = page.getByRole("dialog");
  const slider = dialog.getByRole("slider", { name: "Геометрия" });
  await slider.press("End");
  await click("Применить");
  await page.locator(".pending-settings").waitFor();
  const filtered = await runSearch(() => click("Найти"));
  assert.equal(await page.locator(".pending-settings").count(), 0);
  assert.equal(filtered.weights_used.global_geom, 20);
  assert.deepEqual(filtered.results.map((r) => r.model_id).sort(), [
    "FL-102",
    "FL-103",
    "FL-105",
  ]);
  const exportReady = page.waitForEvent("download");
  await click("Скачать CSV");
  const csv = await readFile(await (await exportReady).path(), "utf8");
  assert.match(csv, /Вес · Геометрия/);
  assert.match(csv, /FL-103/);
  assert.doesNotMatch(csv, /FL-101/);
  await page.locator(".result").first().click();
  await page.locator(".measure").filter({ hasText: "Chamfer" }).waitFor();
  await click("К выдаче");

  await click("Архитектура");
  await click("Габариты");
  await page.waitForFunction(() => {
    const svg = document.querySelector(".diagram object")?.contentDocument;
    return (
      svg?.querySelector('[data-cell-id="faiss"]')?.style.opacity === "0.2"
    );
  });
  const bySize = await runSearch(() =>
    page.locator(".routes .primary").click(),
  );
  assert.equal(bySize.results.length, 6);
  assert.deepEqual(bySize.weights_used, {});
  assert.ok(bySize.results.every((r) => r.dimensions_mm && !r.geometry));

  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto(new URL("#architecture", base).href);
  await click("Форма с ICP");
  const standard = await runSearch(() =>
    page.locator(".routes .primary").click(),
  );
  assert.equal(standard.weights_used.global_geom, 1);
  assert.equal(standard.results[0].model_id, "FL-101");
  await click("Параметры поиска");
  await click("Настроить веса признаков");
  await slider.waitFor();
  assert.ok(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth));
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await click("Закрыть");
  assert.deepEqual(errors, []);
});
