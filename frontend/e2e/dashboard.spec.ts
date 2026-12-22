import { expect, test } from "@playwright/test";

test("navigates across research dashboard tabs and submits text emotion query", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Emotion Research Lab")).toBeVisible();

  await page.getByRole("button", { name: "Text Analysis" }).click();
  await page
    .getByPlaceholder(/Enter an utterance/i)
    .fill("I am genuinely thrilled and grateful for this research outcome!");
  await page.getByRole("button", { name: /Analyze Text Emotion/i }).click();
  await expect(page.getByText(/Token-Level Attention Saliency/i)).toBeVisible();

  await page.getByRole("button", { name: "Model Comparison" }).click();
  await expect(page.getByText(/Unimodal vs Multimodal/i)).toBeVisible();

  await page.getByRole("button", { name: "Prediction History" }).click();
  await expect(page.getByText(/Prediction History/i)).toBeVisible();
});
