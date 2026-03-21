const { chromium } = require('playwright');
const path = require('path');

async function runTest() {
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext();
  const page = await context.newPage();

  try {
    console.log('Navigating to login...');
    await page.goto('http://localhost:5173/login');

    console.log('Logging in...');
    await page.fill('input[type="email"]', 'testuser_satya@example.com');
    await page.fill('input[type="password"]', 'Password123!');
    await page.click('button:has-text("Secure Login")');

    console.log('Waiting for dashboard...');
    await page.waitForURL('**/dashboard');

    console.log('Navigating to image-analysis...');
    await page.goto('http://localhost:5173/image-analysis');
    await page.waitForSelector('#imageFileInput', { state: 'attached' });

    const images = [
      { name: 'REAL', path: 'e:/SATYA-V-2.0/real_and_fake_face/training_real/real_00001.jpg' },
      { name: 'FAKE', path: 'e:/SATYA-V-2.0/real_and_fake_face/training_fake/easy_100_1111.jpg' }
    ];

    for (const img of images) {
      console.log(`\nTesting ${img.name} image: ${img.path}`);
      
      // Clear previous file if any
      await page.reload();
      await page.waitForSelector('#imageFileInput', { state: 'attached' });

      // Set file
      await page.setInputFiles('#imageFileInput', img.path);
      
      console.log('Waiting for Analyze button...');
      await page.waitForSelector('button:has-text("Analyze Image")');
      await page.click('button:has-text("Analyze Image")');

      console.log('Analysis started. Waiting for result...');
      // Wait for the result card to appear. Based on the code, it has text like "Authentic Media" or "Potential Deepfake"
      await page.waitForSelector('h2:has-text("Media"), h2:has-text("Deepfake")', { timeout: 120000 });

      const resultText = await page.textContent('h2');
      const confidenceText = await page.textContent('p:has-text("Confidence")');
      
      console.log(`Result for ${img.name}: ${resultText.trim()}`);
      console.log(`Confidence for ${img.name}: ${confidenceText.trim()}`);

      const screenshotPath = `e:/SATYA-V-2.0/test_result_${img.name.toLowerCase()}.png`;
      await page.screenshot({ path: screenshotPath });
      console.log(`Screenshot saved to ${screenshotPath}`);
    }

  } catch (err) {
    console.error('Test failed:', err);
    await page.screenshot({ path: 'e:/SATYA-V-2.0/test_failure.png' });
  } finally {
    await browser.close();
  }
}

runTest();
