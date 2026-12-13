// Four-step interface. Run after npm run build: PLAYWRIGHT_MODULE=/path/to/playwright/index.mjs node tests/steps-ui.mjs ui
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { resolve, extname } from 'node:path';
import assert from 'node:assert/strict';
const root = resolve(process.argv[2] || 'ui');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
const server = createServer(async (req, res) => {
  try { const path = resolve(root, '.' + (req.url === '/' ? '/index.html' : req.url.split('?')[0])); assert(path.startsWith(root + '/')); const body = await readFile(path); res.setHeader('Content-Type', types[extname(path)] || 'text/plain'); res.end(body); }
  catch { res.statusCode = 404; res.end(); }
});
await new Promise((done) => server.listen(0, '127.0.0.1', done));
const browser = await chromium.launch({ ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}), headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
  page.setDefaultTimeout(8000);
  const errors = []; page.on('pageerror', (error) => errors.push(String(error)));
  await page.addInitScript(() => { localStorage.setItem('reco-language-v1', 'en'); localStorage.setItem('reco-walkthrough-complete-v2', 'yes'); localStorage.setItem('reco-whats-new-seen-v1', '9.9.9'); });
  const box = (id, category, confidence) => ({ id, category, x: 100, y: 100, width: 40, height: 90, source: 'auto', confidence });
  const frame = (id, annotations) => ({ id, relativePath: `${id}.svg`, videoID: 'vid', videoName: 'a.mp4', timestamp: 0, width: 800, height: 400, annotations });
  const state = { connected: true, selectedFolder: '/synthetic', folderName: 'Test', sport: 'basketball', operation: 'ready', progress: 0, message: '', busy: false, error: null, log: '', mlReady: true, projectRoot: '/synthetic',
    frames: [frame('one', [box('sure', 'player', 0.9), box('low', 'player', 0.3)]), frame('two', [box('lower', 'ball', 0.2)])], modelLibrary: { packages: [], activePackageID: null } };
  const second = { ...frame('three', [box('b3', 'ball', 0.9)]), videoID: 'second', videoName: 'b.mp4' };
  let started = null; let imported = null; let added = null; let picked = null; const opened = []; const roles = []; const removed = []; const more = [];
  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/frame') return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"/>' });
    if (path === '/api/events') return route.fulfill({ contentType: 'text/event-stream', body: '' });
    if (path === '/api/status') return route.fulfill({ json: state });
    if (path === '/api/annotations') { const data = route.request().postDataJSON(); state.frames.find((item) => item.id === data.frameId).annotations = data.annotations; return route.fulfill({ json: { status: state } }); }
    if (path === '/api/ml-labeling/info') return route.fulfill({ json: { folder: '', videos: [], categories: ['ball', 'player', 'referee', 'hoop'], prompts: { ball: ['basketball'] }, images: { all: 2, unlabelled: 0, candidates: 0 }, trainedClasses: ['ball'], tier: 'strong', mlReady: true, licenseAccepted: true, vlmModels: ['qwen'], maxImages: 100 } });
    if (path === '/api/ml-labeling/start') { started = route.request().postDataJSON(); return route.fulfill({ json: {} }); }
    if (path === '/api/projects') return route.fulfill({ json: { home: '/home/Reco Trainer', projects: [{ id: 'now', name: 'Test', place: '/', current: true, missing: false, sport: 'basketball', images: 2 }, { id: 'away', name: 'Away', place: '/', current: false, missing: true, sport: null, images: 0 }, { id: 'hall', name: 'Hall', place: '/', current: false, missing: false, sport: 'handball', images: 7 }] } });
    if (path === '/api/open-project' || path === '/api/new-project') { opened.push([path, route.request().postDataJSON()]); return route.fulfill({ json: { status: state } }); }
    if (path === '/api/video-role') { const data = route.request().postDataJSON(); roles.push(data); state.videoRoles = { [data.videoID]: data.role }; return route.fulfill({ json: { status: state } }); }
    if (path === '/api/remove-video') { removed.push(route.request().postDataJSON().videoIDs); state.frames = state.frames.filter((item) => item.videoID !== 'second'); return route.fulfill({ json: { status: state } }); }
    if (path === '/api/restore-video') { removed.push('back'); state.frames = [...state.frames, second]; return route.fulfill({ json: { status: state } }); }
    if (path === '/api/working-videos') return route.fulfill({ json: { count: 2 } });
    if (path === '/api/more-images') { more.push(route.request().postDataJSON()); return route.fulfill({ json: { needsFile: more.length === 1 } }); }
    if (path === '/api/ml-labeling/select') picked = route.request().postDataJSON().pick;
    if (path === '/api/ml-labeling/select') return route.fulfill({ json: { folder: '/new', videos: [{ index: 0, name: 'old.mp4', duration: 60, width: 800, height: 400, known: true }, { index: 1, name: 'b.mp4', duration: 75, width: 800, height: 400 }, { index: 2, name: 'c.mp4', duration: 75, width: 800, height: 400 }] } });
    if (path === '/api/add-videos/start') { added = route.request().postDataJSON(); return route.fulfill({ json: {} }); }
    if (path === '/api/import-classes') return route.fulfill({ json: { kind: 'onnx', fileName: 'hoops.onnx', inputSize: 1280, license: '', categories: ['ball', 'player', 'referee', 'hoop'], classes: [{ name: 'Basketball', suggested: 'ball' }, { name: 'Fan', suggested: null }, { name: 'shooter', suggested: null }] } });
    if (path === '/api/import-onnx') { imported = route.request().postDataJSON(); return route.fulfill({ json: {} }); }
    return route.fulfill({ json: {} });
  });
  await page.route('https://api.github.com/**', (route) => route.fulfill({ json: {} }));
  await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'domcontentloaded' });
  await page.locator('.interface-switch').click();
  const step = (index) => page.locator('.steps-nav button').nth(index).click();
  await page.locator('.steps-video em.missing').waitFor();

  await step(1);
  await page.getByRole('button', { name: 'Start labeling', exact: true }).click();
  await page.getByRole('button', { name: 'Continue without a field' }).click();
  for (let i = 0; i < 20 && !started; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(started?.methods, ['sam3', 'model']); assert.deepEqual(started.categories, ['ball', 'player', 'referee', 'hoop']); assert.equal(started.vlmCheck, true);

  await step(2);
  const left = (count) => page.getByText(count === 1 ? '1 uncertain box left' : `${count} uncertain boxes left`).waitFor();
  await left(2); await page.getByRole('heading', { name: /Ball/ }).waitFor();  // the least certain box comes first
  await page.keyboard.press('Enter'); await left(1);
  assert.equal(state.frames[1].annotations[0].source, 'manual');
  await page.keyboard.press('3');
  await page.getByRole('heading', { name: 'Nothing uncertain left' }).waitFor();
  assert.deepEqual([state.frames[0].annotations[1].category, state.frames[0].annotations[1].confidence], ['referee', null]);
  assert.equal(state.frames[0].annotations[0].source, 'auto', 'a clear box is not touched by an answer');
  await page.keyboard.press('Control+z'); await left(1); assert.equal(state.frames[0].annotations[1].category, 'player');
  await page.keyboard.press('0');
  await page.getByRole('button', { name: 'Confirm 1 clear box' }).click();
  for (let i = 0; i < 20 && state.frames[0].annotations[0].source === 'auto'; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(state.frames[0].annotations.map((item) => [item.id, item.source]), [['sure', 'manual']]);

  // Shortcuts of the picture editor must not change boxes outside "All images".
  await step(0); await page.keyboard.press('Delete'); await page.keyboard.press('2'); await page.waitForTimeout(200);
  assert.equal(state.frames[0].annotations.length, 1);

  // Adding videos only takes images: no search terms, no area, and no video twice.
  await page.getByText('There are 2 new videos in the working folder.').waitFor();
  await page.locator('.steps-add').getByRole('button', { name: 'Videos', exact: true }).click();
  assert.equal(await page.locator('.add-videos li.known input').isDisabled(), true);
  await page.getByLabel(/c\.mp4/).uncheck(); await page.locator('.add-videos-count input').fill('40');
  await page.locator('.add-videos button[type=submit]').click();
  for (let i = 0; i < 20 && !added; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([added?.videos, added?.framesPerVideo], [[1], 40]); assert.equal(picked, 'files');

  // More images from one video; when the file has moved, the user points at it.
  await page.getByRole('button', { name: 'More images' }).click();
  await page.locator('.add-videos-count input').fill('12');
  await page.getByRole('button', { name: 'Get images' }).click(); await page.getByRole('button', { name: 'Find video' }).click();
  await page.locator('.add-videos').waitFor({ state: 'detached' });
  assert.deepEqual(more.map((item) => [item.videoID, item.count, item.locate]), [['vid', 12, false], ['vid', 12, true]]);

  // A foreign model: its names are matched with ours while importing, the rest is left out.
  await step(3); await page.getByRole('button', { name: 'My models' }).click();
  await page.getByRole('button', { name: 'Import ONNX model' }).click();
  await page.getByLabel('shooter').selectOption('player');
  await page.locator('.import-classes button[type=submit]').click();
  for (let i = 0; i < 20 && !imported; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([imported?.classNames, imported?.inputSize, imported?.name, imported?.chosen], ['ball,-,player', 1280, 'hoops', true]);

  // Projects: switch from the header, and create one.
  await page.locator('.project-name').click();
  assert.equal(await page.getByRole('button', { name: /Away/ }).isDisabled(), true);
  await page.getByRole('button', { name: /Hall/ }).click();
  await page.locator('.project-name').click(); await page.getByRole('button', { name: 'New project' }).click();
  await page.getByLabel('Name').fill('Cup'); await page.getByLabel(/^Sport/).selectOption('handball');
  await page.getByRole('button', { name: 'Create', exact: true }).click(); await page.locator('.new-project').waitFor({ state: 'detached' });
  assert.deepEqual(opened.map(([path, data]) => [path, data.id ?? data.name, data.sport]), [['/api/open-project', 'hall', undefined], ['/api/new-project', 'Cup', 'handball']]);

  // One video: what it is used for, remove it, and bring it back.
  state.frames = [...state.frames, second]; state.splits = { roles: { one: 'train', two: 'train', three: 'valid' }, counts: { train: 2, valid: 1, test: 0 }, problems: [] };
  await page.reload();
  const card = page.locator('.steps-card', { hasText: 'b.mp4' });
  assert.match(await card.getByLabel('Use for').innerText(), /Automatic \(Validation\)/);
  await card.getByLabel('Use for').selectOption('test');
  for (let i = 0; i < 20 && !roles.length; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([roles[0].videoID, roles[0].role], ['second', 'test']);
  await card.getByRole('button', { name: 'Remove' }).click();
  await page.getByText('Images leaving the project: 1. With labels: 1.').waitFor();
  await page.locator('.remove-video button[type=submit]').click(); await card.waitFor({ state: 'detached' });
  await page.getByRole('button', { name: 'Undo' }).click(); await card.waitFor();
  assert.deepEqual(removed, [['second'], 'back']);

  await page.getByRole('button', { name: 'Settings' }).click();
  await page.getByRole('button', { name: 'Back to the previous interface' }).click();
  await page.locator('.preview-header').waitFor();
  assert.deepEqual(errors, []);
  console.log('steps-ui ok');
} finally { await browser.close(); server.close(); }
