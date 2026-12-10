import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/doodle-recognizer/");
  await expect(page.getByTestId("model-status")).toHaveAttribute("data-status", "ready", { timeout: 40_000 });
});

test("recognizes an example star and exposes the controls", async ({ page }) => {
  await expect(page.getByRole("heading", { name: "낙서 인식기" })).toBeVisible();
  const clear = page.getByRole("button", { name: "지우기" });
  const undo = page.getByRole("button", { name: "되돌리기" });
  const clearBox = await clear.boundingBox();
  const undoBox = await undo.boundingBox();
  expect(clearBox?.height).toBeGreaterThanOrEqual(44);
  expect(undoBox?.height).toBeGreaterThanOrEqual(44);

  await page.getByRole("button", { name: "별", exact: true }).click();
  await expect(page.getByTestId("top-prediction")).toHaveText("별", { timeout: 15_000 });
  await expect(page.getByTestId("feature-maps")).toBeVisible();
  await expect(page.getByTestId("vision-panel")).toContainText("28×28");

  await clear.click();
  await expect(page.getByTestId("predictions-empty")).toBeVisible();
});

test("starts a 20-second drawing round", async ({ page }) => {
  await page.getByRole("tab", { name: "20초 안에 그려라" }).click();
  await expect(page.getByTestId("game-prompt")).toBeVisible();
  await expect(page.getByTestId("game-timer")).toContainText("초");
  const prompt = await page.getByTestId("game-prompt").innerText();
  expect(prompt.length).toBeGreaterThan(0);
});

test("does not overflow a phone-width layout", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
  expect(overflow).toBe(false);
  const clear = page.getByRole("button", { name: "지우기" });
  const box = await clear.boundingBox();
  expect(box?.height).toBeGreaterThanOrEqual(44);
});
