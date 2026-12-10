import { mkdirSync, rmSync } from "node:fs";
import { expect, test } from "@playwright/test";

test.skip(!process.env.CAPTURE, "set CAPTURE=1 to record the README demo");

test("capture hero and gif frames", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.goto("/doodle-recognizer/");
  await expect(page.getByTestId("model-status")).toHaveAttribute("data-status", "ready", { timeout: 40_000 });
  await page.evaluate(() => document.fonts.ready);

  const frameDir = "/tmp/doodle-frames";
  rmSync(frameDir, { recursive: true, force: true });
  mkdirSync(frameDir, { recursive: true });
  let frame = 0;
  const snap = async () => {
    frame += 1;
    await page.screenshot({ path: `${frameDir}/${String(frame).padStart(2, "0")}.png` });
  };

  await snap();
  const canvas = page.getByTestId("draw-canvas");
  const box = await canvas.boundingBox();
  if (!box) throw new Error("canvas missing");
  const points: [number, number][] = [];
  for (let index = 0; index < 10; index += 1) {
    const angle = -Math.PI / 2 + index * (Math.PI / 5);
    const radius = index % 2 === 0 ? 0.36 : 0.15;
    points.push([0.5 + radius * Math.cos(angle), 0.52 + radius * Math.sin(angle)]);
  }
  const first = points[0];
  if (!first) throw new Error("star missing");
  points.push(first);
  await page.mouse.move(box.x + first[0] * box.width, box.y + first[1] * box.height);
  await page.mouse.down();
  await snap();
  for (const point of points.slice(1)) {
    await page.mouse.move(box.x + point[0] * box.width, box.y + point[1] * box.height, { steps: 8 });
    await page.waitForTimeout(160);
    await snap();
  }
  await page.mouse.up();
  await expect(page.getByTestId("top-prediction")).toHaveText("별", { timeout: 10_000 });
  await snap();
  await snap();
  await snap();
  await page.screenshot({ path: "/workspace/docs/hero.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "/tmp/doodle-mobile.png", fullPage: true });
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.getByRole("tab", { name: "20초 안에 그려라" }).click();
  await expect(page.getByTestId("game-prompt")).toBeVisible();
  await page.screenshot({ path: "/tmp/doodle-game.png" });
});
