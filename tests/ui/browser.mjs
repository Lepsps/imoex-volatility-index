import {chromium} from 'playwright';
import assert from 'node:assert/strict';
import {fixture} from './fixture.mjs';

const plotly = '.venv/lib/python3.12/site-packages/plotly/package_data/plotly.min.js';
const browser = await chromium.launch();
try {
  for (const width of [320, 390, 768, 1440]) {
    const page = await browser.newPage({viewport: {width, height: 900}, hasTouch: width < 600});
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));
    let data = structuredClone(fixture),
      broken = false,
      failed = false;
    let releasePlot;
    const loaded = new Promise((resolve) => {
      releasePlot = resolve;
    });
    await page.route('**/*', async (route) => {
      const url = new URL(route.request().url());
      if (url.hostname !== 'dashboard.test') return route.abort();
      const path = url.pathname;
      if (path.startsWith('/api/'))
        return failed ? route.fulfill({status: 503, body: 'Unavailable'}) : route.fulfill({json: data});
      if (path === '/assets/plotly.js' && broken) return route.abort();
      if (path === '/assets/plotly.js') await loaded;
      const file =
        path === '/'
          ? 'ui/dist/index.html'
          : path === '/assets/plotly.js'
            ? plotly
            : path === '/assets/source-sans-3.woff2'
              ? 'static/source-sans-3.woff2'
              : 'ui/dist/' + path.split('/').at(-1);
      if (path.endsWith('.ico')) return route.abort();
      await route.fulfill({path: file});
    });
    await page.goto('http://dashboard.test/');
    await page.locator('.direction-panel').waitFor();
    await page.locator('.freshness').filter({hasText: '11 декабря 2026'}).waitFor();
    assert.match(await page.locator('.date-choice').innerText(), /4 декабря 2026/);
    assert.match(await page.locator('.horizon').innerText(), /7.*11 дек/);
    await page.getByRole('button', {name: 'Терминал', exact: true}).click();
    await page.locator('.terminal-grid .plot-area').waitFor();
    await page.getByTitle('Предыдущая сессия').click();
    await page.locator('.date-choice').filter({hasText: '27 ноября 2026'}).waitFor();
    await page.getByRole('button', {name: 'Обзор', exact: true}).click();
    await page.locator('.return-latest').click();
    await page.locator('.date-choice').filter({hasText: '4 декабря 2026'}).waitFor();
    await page.getByRole('button', {name: 'Качество модели', exact: true}).click();
    await page.locator('.review-grid').waitFor();
    await page.getByRole('button', {name: 'Обзор', exact: true}).click();
    await page.locator('.date-choice').click();
    await page.locator('dialog.calendar[open]').waitFor();
    await page.keyboard.press('Escape');
    const tab = (label) => page.getByRole('tab', {name: label}).click();
    await page.keyboard.press('Tab');
    assert.ok(await page.evaluate(() => document.activeElement !== document.body));
    await page.locator('[aria-controls="about-panel"]').focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('Enter');
    await page.locator('#published-panel').waitFor();
    await page.getByText('Загружаем график…').waitFor();
    releasePlot();
    await tab('Тест модели');
    await page.locator('.plot .main-svg').first().waitFor();
    assert.match(await page.locator('.report-details').innerText(), /1,80%/);
    assert.ok(
      await page
        .locator('.plot')
        .evaluate((el) => el.data.every((t) => t.hovertemplate.includes('Ориентир'))),
    );
    const tooltip = await page.locator('.plot').evaluate((el) => el.data[0].customdata.at(-1));
    assert.deepEqual(tooltip.slice(0, 6), [
      '20.11.2026',
      '1,23%',
      '1,33%',
      '27.11.2026',
      '0,10 п. п.',
      '1,80%',
    ]);
    await page.getByLabel('Дата прогноза').selectOption('2026-07-15');
    await page.locator('.report-details').getByText('3,33%').waitFor();
    await page.getByRole('button', {name: '1 мес.', exact: true}).click();
    assert.ok((await page.locator('optgroup option').count()) < 30);
    await page.locator('#test-panel').getByRole('button', {name: 'Направление', exact: true}).click();
    await page.locator('.report-details').getByText('-0,75%').waitFor();
    await tab('Публикации');
    await page.getByText('Опубликованных прогнозов пока нет.').waitFor();
    await page.locator('#published-panel').getByRole('button', {name: 'Волатильность', exact: true}).click();
    await page.locator('.version-choice').selectOption('9'.repeat(16));
    await page.getByText(/здесь нет прогноза/).waitFor();
    await page.getByRole('button', {name: /Перейти к/}).click();
    await page
      .getByText(/Опубликован вовремя/)
      .last()
      .waitFor();
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1),
      'overflow at ' + width,
    );
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '100%';
    });
    failed = true;
    const refresh = page.getByRole('button', {name: /Обновить данные/});
    await refresh.click();
    await page.getByText(/Показан прежний отчёт/).waitFor();
    failed = false;
    data.data.status = 'cache';
    await refresh.click();
    await page.locator('.source-state').filter({hasText: 'Сохранённые данные'}).waitFor();
    data = {
      ...data,
      direction: null,
      direction_experimental: false,
      direction_history: [],
      direction_status: 'unavailable',
    };
    broken = true;
    await page.reload();
    await tab('Тест модели');
    await page.getByText(/График не загрузился/).waitFor();
    assert.equal(await page.locator('.direction-panel').count(), 0);
    assert.match(await page.locator('.report-details').innerText(), /1,80%/);
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
