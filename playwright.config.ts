import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'tests',
  timeout: 60000,
  expect: { timeout: 10000 },
  use: {
    baseURL: 'http://127.0.0.1:5173',
    channel: 'chrome',
    viewport: {width: 960, height: 600},
    launchOptions: { args: ['--enable-unsafe-swiftshader'] },
  },
  webServer: {
    reuseExistingServer: true,
    command: 'npm run dev -- --host 127.0.0.1 --port 5173 --strictPort',
    url: 'http://127.0.0.1:5173'
  }
})
