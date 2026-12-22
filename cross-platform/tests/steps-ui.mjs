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
  let started = null; let imported = null; let added = null; let picked = null; const opened = []; const roles = []; const removed = []; const calls = []; const hardCases = []; const share = { items: [], videoAreas: {}, indoor: true, flux: 'download', videos: [{ id: 'vid', name: 'a.mp4' }, { id: 'youth', name: 'youth.mp4' }] }; const reco = { files: {}, duration: 5400, offset: 0, field: false, result: null, ball: true }; let clearView = false; const more = [];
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
    if (['/api/benchmark-ground-truth', '/api/benchmark', '/api/activate-model', '/api/combine-models', '/api/simulate-ball-tracking', '/api/simulation-gaps'].includes(path)) { calls.push([path, route.request().postDataJSON()]); return route.fulfill({ json: { status: state } }); }
    if (path === '/api/simulation-frame') return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"/>' });
    if (path === '/api/reco-view/image' || path === '/api/reco-view/preview') return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450"/>' });
    if (path === '/api/reco-view/start') { calls.push([path, route.request().postDataJSON()]); return route.fulfill({ json: {} }); }
    if (path === '/api/reco-view/pick') reco.files[route.request().postDataJSON().part] = { name: 'x', found: true };
    if (path.startsWith('/api/reco-view')) return route.fulfill({ json: reco });
    if (path === '/api/share') return route.fulfill({ json: share });
    if (path === '/api/share/image') return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"/>' });
    if (path.startsWith('/api/share/') || path === '/api/export-dataset') { calls.push([path, route.request().postDataJSON()]); return route.fulfill({ json: {} }); }
    if (path === '/api/hard-cases') return route.fulfill({ json: { cases: hardCases, videos: [{ id: 'vid', name: 'a.mp4', images: 2, found: true }, { id: 'gone', name: 'gone.mp4', images: 4, found: false }], modelKnowsBall: true } });
    if (path === '/api/hard-cases/image') return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"/>' });
    if (path.startsWith('/api/hard-cases/')) { calls.push([path, route.request().postDataJSON()]); return route.fulfill({ json: {} }); }
    if (path === '/api/video-role') { const data = route.request().postDataJSON(); roles.push(data); state.videoRoles = { [data.videoID]: data.role }; return route.fulfill({ json: { status: state } }); }
    if (path === '/api/remove-video') { removed.push(route.request().postDataJSON().videoIDs); state.frames = state.frames.filter((item) => item.videoID !== 'second'); return route.fulfill({ json: { status: state } }); }
    if (path === '/api/restore-video') { removed.push('back'); state.frames = [...state.frames, second]; return route.fulfill({ json: { status: state } }); }
    if (path === '/api/clear-view') return clearView ? route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"/>' }) : route.fulfill({ status: 409, json: { error: 'needs at least 5 images' } });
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

  // Looks: chosen in the settings, kept after a reload, never in the old interface.
  const look = () => page.evaluate(() => document.documentElement.dataset.look);
  assert.equal(await look(), 'modern');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  const headers = new Set();
  for (const name of ['Modern', 'Peaches', 'Doors', 'Pinguin']) {
    await page.getByRole('button', { name, exact: true }).click();
    assert.equal(await look(), name.toLowerCase());
    headers.add(await page.locator('.steps-header').evaluate((node) => { const tab = getComputedStyle(node.querySelector('.steps-nav button')); return `${getComputedStyle(node).backgroundColor} ${tab.borderRadius}`; }));
  }
  assert.equal(headers.size, 4, 'every look differs');
  await page.reload(); await page.locator('.steps-nav').waitFor(); assert.equal(await look(), 'pinguin');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('button', { name: 'Back to the previous interface' }).click();
  await page.locator('.interface-switch').waitFor(); assert.equal(await look(), undefined);
  await page.locator('.interface-switch').click();
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('button', { name: 'Modern', exact: true }).click(); await page.keyboard.press('Escape');

  await step(1);
  await page.getByRole('button', { name: 'Start labeling', exact: true }).click();
  await page.getByRole('button', { name: 'Continue without a field' }).click();
  for (let i = 0; i < 20 && !started; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(started?.methods, ['sam3', 'model']); assert.deepEqual(started.categories, ['ball', 'player', 'referee', 'hoop']); assert.equal(started.vlmCheck, true);

  await step(2);
  const left = (count) => page.getByText(count === 1 ? '1 uncertain box left' : `${count} uncertain boxes left`).waitFor();
  await left(2); await page.getByRole('heading', { name: /Ball/ }).waitFor();  // the least certain box comes first
  await page.keyboard.press('Enter'); await left(1);
  await page.getByRole('button', { name: /^No 0$/ }).waitFor();  // a clear No next to Yes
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

  // Field editor: without players when that is possible, the original otherwise and on request.
  const picture = page.locator('.field-workspace img'); const without = page.getByLabel('Hide players');
  await page.locator('.steps-video').first().click();
  await page.getByText('needs at least 5 images').waitFor(); assert.match(await picture.getAttribute('src'), /api\/frame/);
  await page.locator('.field-workspace').getByRole('button', { name: 'Cancel' }).click();
  clearView = true; await page.locator('.steps-video').first().click();
  await page.waitForFunction(() => document.querySelector('.field-workspace img')?.getAttribute('src')?.startsWith('blob:'));
  await without.uncheck(); assert.match(await picture.getAttribute('src'), /api\/frame/);
  await page.locator('.field-workspace').getByRole('button', { name: 'Cancel' }).click();
  await page.locator('.steps-video').first().click(); assert.equal(await without.isChecked(), false);
  await page.locator('.field-workspace').getByRole('button', { name: 'Cancel' }).click();

  // Model comparison: says what is missing, then compares on the checked test images.
  const openCompare = async () => { await page.getByRole('button', { name: /Train$/ }).click(); await page.getByRole('button', { name: 'My models' }).click(); await page.getByRole('button', { name: /^Compare/ }).click(); };
  const heldOut = { ...frame('test', [box('t', 'player', 0.9)]), videoID: 'held', videoName: 'c.mp4', heldOut: true, reviewStatus: 'candidate' };
  state.frames = [...state.frames, heldOut];
  const model = (packageID, isActive) => ({ packageID, displayName: packageID.toUpperCase(), sport: 'basketball', modelSize: 'nano', classes: ['ball', 'player'], isActive });
  state.modelLibrary = { packages: [model('m1', true), model('m2', false)], activePackageID: 'm1' };
  await page.reload(); await openCompare();
  assert.equal(await page.getByRole('button', { name: 'Compare', exact: true }).isDisabled(), true);
  await page.getByRole('button', { name: 'Check test images' }).click(); await page.locator('.independent-review').waitFor();
  heldOut.reviewStatus = 'reviewed'; heldOut.annotations[0].source = 'manual';
  await page.reload(); await openCompare();
  await page.getByRole('button', { name: 'Compare', exact: true }).click();
  for (let i = 0; i < 20 && calls.length < 2; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(calls.map(([path]) => path), ['/api/benchmark-ground-truth', '/api/benchmark']);
  const small = (found, wrong) => ({ ball: { groundTruth: 5, sizeEdges: [12, 16, 24], groundTruthBySize: [2, 1, 1, 1], levels: [{ threshold: .35, found, falsePositives: wrong, foundBySize: [found - 3, 1, 1, 1] }, { threshold: .5, found: 3, falsePositives: 1, foundBySize: [0, 1, 1, 1] }, { threshold: .7, found: 2, falsePositives: 0, foundBySize: [0, 0, 1, 1] }] } });
  const scores = (ball, player) => ({ qualityScore: 50, mAP50: .5, precision: .5, recall: .5, f1: .5, meanIoU: .5, truePositives: 5, falsePositives: 1, falseNegatives: 5, perClass: { ball: { ap50: ball, groundTruth: 5, truePositives: 2, recall: .4 }, player: { ap50: player, groundTruth: 5, truePositives: 3, recall: .6 } } });
  state.benchmark = { groundTruth: { frameCount: 1, annotationCount: 1, classes: ['ball', 'player'], datasetID: 'd' }, latest: { datasetID: 'd', matchesGroundTruth: true, frameCount: 1, annotationCount: 1, modelCount: 2, successfulModelCount: 2, threshold: .05, device: 'cpu', rankingMethod: '', classes: ['ball', 'player'], results: [{ rank: 1, packageID: 'm2', status: 'completed', metrics: scores(.9, .2), smallObjects: small(5, 9), meanLatencyMs: 12 }, { rank: 2, packageID: 'm1', status: 'completed', metrics: scores(.1, .8), smallObjects: small(4, 2) }] } };
  await page.reload(); await openCompare();
  await page.getByRole('heading', { name: '“M2” does best' }).waitFor();
  // Balls by size, counted by centre distance, at three confidence levels.
  const sizes = page.locator('section', { has: page.getByRole('heading', { name: 'Ball by size' }) });
  const sizeRow = async (name) => (await sizes.getByRole('row', { name: new RegExp(`^${name}`) }).getByRole('cell').allTextContents());
  assert.deepEqual(await sizes.getByRole('columnheader').allTextContents(), ['Model', 'under 12 px (2)', '12–16 px (1)', '16–24 px (1)', '24 px and more (1)', 'Found (5)', 'False alarms']);
  assert.deepEqual(await sizeRow('M2'), ['2', '1', '1', '1', '5', '9']);
  await sizes.getByRole('button', { name: 'from 70%' }).click();
  assert.deepEqual(await sizeRow('M2'), ['0', '0', '1', '1', '2', '0']);
  assert.equal(await sizes.getByRole('button', { name: 'from 70%' }).getAttribute('aria-pressed'), 'true');
  if (process.env.SHOT) { await page.mouse.move(0, 0); await page.waitForTimeout(400); await page.screenshot({ path: process.env.SHOT }); }
  await page.locator('.compare-list').getByRole('button', { name: 'Use' }).click();
  await page.getByRole('button', { name: 'Create combined model' }).click();
  for (let i = 0; i < 20 && calls.length < 4; i += 1) await page.waitForTimeout(100);
  assert.equal(calls[2][1].packageID, 'm2');
  assert.deepEqual(calls[3][1].members, [{ packageID: 'm2', categories: ['ball'] }, { packageID: 'm1', categories: ['player'] }]);

  // Ball tracking as in Reco: choose both cameras and the calibration, then see what Reco makes of the finds.
  calls.length = 0;
  const tool = async (name) => { await page.getByRole('button', { name: 'Tools' }).click(); await page.locator('.steps-menu').getByRole('button', { name, exact: true }).click(); };
  await tool('Ball tracking as in Reco');
  await page.getByText(/finished panorama does not fit/).waitFor();
  const follow = page.getByRole('button', { name: 'Follow the ball' });
  for (const part of ['Left camera', 'Right camera', 'Reco calibration']) { assert.equal(await follow.count(), 0); await page.getByRole('button', { name: `${part}: Choose` }).click(); await page.getByRole('button', { name: `${part}: Change` }).waitFor(); }
  // The slider moves the whole section; the fields change its ends.
  await page.getByLabel('Move the slider until you see the scene.').fill('1500');
  assert.deepEqual([await page.getByLabel('From').inputValue(), await page.getByLabel('To', { exact: true }).inputValue()], ['25:00', '25:25']);
  await page.locator('.reco-preview img[src*="at=1500"]').nth(1).waitFor();
  await page.getByLabel('To', { exact: true }).fill('24:00'); assert.equal(await follow.isDisabled(), true); await page.getByText(/end has to be after/).waitFor();
  await page.getByLabel('To', { exact: true }).fill('25:40');
  await page.getByRole('button', { name: 'Compare two' }).click();
  assert.equal(await follow.isDisabled(), true); // twice the same model
  await page.getByLabel(/^Model B/).selectOption('m2');
  calls.length = 0; await follow.click();
  for (let i = 0; i < 20 && !calls.length; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(calls[0], ['/api/reco-view/start', { packages: ['', 'm2'], length: 40, start: 1500, mode: 'players', every: 3, offset: null, language: 'en' }]);
  const find = { camera: 'right', x: .5, y: .5, width: .01, height: .02, confidence: .4 };
  const steps = Array.from({ length: 40 }, (_, index) => index < 20 ? { state: 'tracking', ball: find } : index < 30 ? { state: 'holding', ball: find } : { state: 'lost', ball: null });
  reco.result = { id: 'run', videos: { left: 'l.mp4', right: 'r.mp4' }, fps: 20, start: 5, count: 40, offset: 0, soundOffset: -95, sizes: { left: [800, 450], right: [800, 450] }, models: [{ name: 'M2', package: 'm2', players: true, steps, others: steps.map((_, index) => index ? [] : [{ ...find, camera: 'left' }]), counts: { tracking: 60, holding: 30, lost: 30 } }] };
  await page.reload(); await tool('Ball tracking as in Reco');
  await page.getByRole('heading', { name: 'Ball detected 50 % of the time' }).waitFor();
  const now = page.locator('.tracking-state h4'); const at = page.getByLabel('Position in the video');
  await now.getByText('Detected').waitFor(); assert.equal(await page.locator('.reco-found figure').nth(0).locator('rect').count(), 1); assert.equal(await page.locator('.reco-found figure').nth(1).locator('rect').count(), 1);
  assert.equal(await page.locator('.reco-samples button').count(), 12);
  await at.fill('25'); await now.getByText('Held').waitFor();
  await page.getByRole('button', { name: 'Next place without ball' }).click(); await now.getByText('Lost').waitFor(); assert.equal(await at.inputValue(), '30');
  // The sound says the cameras are apart: offer the same section with that value.
  calls.length = 0; await page.getByRole('button', { name: 'Watch with -95' }).click();
  for (let i = 0; i < 20 && !calls.length; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([calls[0][1].offset, calls[0][1].start, calls[0][1].length, calls[0][1].packages], [-95, 5, 2, ['m2']]);
  // Two models on the same images: B loses the ball at once.
  reco.result = { ...reco.result, id: 'duel', models: [reco.result.models[0], { ...reco.result.models[0], name: 'M1', package: 'm1', steps: steps.map((step, index) => index < 10 ? step : { state: 'lost', ball: null }), counts: { tracking: 30, holding: 0, lost: 90 } }] };
  await page.reload(); await tool('Ball tracking as in Reco');
  await page.getByRole('heading', { name: 'A stays on the ball longer' }).waitFor();
  assert.deepEqual(await page.locator('.reco-duel dd').allTextContents(), ['25 %', '25 %', '0 %', '50 %']);
  await page.getByRole('button', { name: 'Next difference' }).click(); assert.equal(await page.getByLabel('Position in the video').inputValue(), '10');

  // Tricky images: search, answer with keys and clicks, take them over.
  calls.length = 0;
  await page.getByRole('button', { name: 'Find tricky images' }).click();
  await page.getByLabel(/^gone\.mp4/).isDisabled();
  await page.getByRole('button', { name: /^Quick/ }).click(); await page.getByRole('button', { name: 'Search', exact: true }).click();
  for (let i = 0; i < 20 && !calls.length; i += 1) await page.waitForTimeout(100);
  assert.deepEqual(calls[0], ['/api/hard-cases/find', { videos: ['vid'], effort: 'quick', language: 'en' }]);
  const trail = [0, 1, 2].map((index) => ({ file: `t/${index}.jpg`, ball: null }));
  const hard = (id, kind, guess) => ({ id, kind, videoName: 'a.mp4', timestamp: 65, width: 800, height: 400, guess, at: 1, trail });
  hardCases.push(hard('lost', 'lost', null), hard('weak', 'weak', { x: 100, y: 100, width: 20, height: 20, confidence: .1 }), hard('third', 'jump', { x: 300, y: 100, width: 20, height: 20, confidence: .1 }));
  await page.reload(); await tool('Find tricky images'); calls.length = 0;
  await page.getByRole('heading', { name: 'Is this the ball?' }).waitFor(); await page.getByText('0 of 3 answered').waitFor();
  await page.keyboard.press('Enter'); await page.getByText('1 of 3 answered').waitFor();
  await page.keyboard.press('0'); await page.getByText('2 of 3 answered').waitFor();
  await page.getByRole('heading', { name: 'Where is the ball?' }).waitFor();
  const big = await page.locator('.hard-picture').boundingBox(); await page.mouse.click(big.x + big.width / 2, big.y + big.height / 2);
  await page.getByRole('button', { name: /^Yes, this is the ball/ }).click(); await page.getByRole('heading', { name: 'All answered' }).waitFor();
  assert.deepEqual(calls.slice(0, 2).map(([, data]) => [data.id, data.answer?.x ?? data.answer]), [['weak', 100], ['third', 'none']]);
  assert.equal(calls[2][1].id, 'lost'); assert(Math.abs(calls[2][1].answer.x + calls[2][1].answer.width / 2 - 400) < 2, JSON.stringify(calls[2]));
  await page.getByRole('button', { name: 'Add 3 images' }).click(); await page.getByRole('button', { name: 'Go to checking' }).waitFor();
  assert.equal(calls.at(-1)[0], '/api/hard-cases/adopt');

  // Sharing a dataset: prepare, look at every image, cover something, create it from the approved ones.
  calls.length = 0; await tool('Export dataset'); await page.getByRole('button', { name: 'Continue', exact: true }).click();
  await page.getByRole('switch', { name: /New hall/ }).check();
  await page.getByRole('button', { name: 'Prepare images' }).click();
  for (let i = 0; i < 20 && !calls.length; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([calls[0][0], calls[0][1].hall, calls[0][1].court, calls[0][1].players], ['/api/share/prepare', true, false, false]);
  // New players need a person to say which videos show only adults.
  await page.getByRole('switch', { name: /New players/ }).check(); assert(await page.getByRole('button', { name: 'Prepare images' }).isDisabled());
  await page.getByRole('checkbox', { name: 'a.mp4' }).check(); await page.getByText(/about 16 GB/).waitFor(); await page.getByRole('button', { name: 'Prepare images' }).click();
  for (let i = 0; i < 20 && calls.length < 2; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([calls[1][1].players, calls[1][1].adults], [true, ['vid']]);
  share.swap = { hall: true, court: false, players: false };
  const shared = (id, look) => ({ id, key: id, video: 'vid', videoName: 'a.mp4', width: 800, height: 400, look, areas: [], answer: null });
  share.items.push(shared('plain', []), shared('odd', [[.4, .4, .1, .1]]));
  await page.reload(); await tool('Export dataset'); await page.getByRole('button', { name: 'Continue', exact: true }).click(); calls.length = 0;
  await page.getByText(/please look closely/).waitFor(); // the one with a place to look at comes first
  await page.getByRole('button', { name: 'Original', exact: true }).click(); assert.match(await page.locator('.share .hard-picture image').getAttribute('href'), /api\/frame\?id=odd/);
  await page.getByRole('button', { name: 'Result', exact: true }).click(); assert.match(await page.locator('.share .hard-picture image').getAttribute('href'), /share\/image\?id=odd/);
  await page.getByRole('button', { name: 'In the whole video' }).click();
  const shot = await page.locator('.share .hard-picture').boundingBox();
  await page.mouse.move(shot.x + shot.width * .3, shot.y + shot.height * .5); await page.mouse.down(); await page.mouse.move(shot.x + shot.width * .5, shot.y + shot.height * .6, { steps: 3 }); await page.mouse.up();
  await page.locator('.hard-picture .share-cover').waitFor();
  await page.keyboard.press('Enter'); await page.getByText('1 of 2 checked').waitFor();
  await page.locator('.hard-picture .share-cover').waitFor(); // the same camera is covered in the next image too
  await page.keyboard.press('0'); await page.getByRole('heading', { name: 'All images checked' }).waitFor();
  assert.equal(calls[0][1].scope, 'video'); assert.equal(calls[0][1].areas.length, 1);
  assert.deepEqual(calls.slice(1).map(([, data]) => [data.id, data.answer]), [['odd', 'good'], ['plain', 'out']]);
  // Another setting needs new pictures first; back again and the approved ones can go.
  await page.getByRole('switch', { name: /New court/ }).check(); await page.getByRole('button', { name: 'Prepare with the new setting' }).waitFor();
  assert(await page.getByRole('button', { name: 'Create dataset with 1 image' }).isDisabled());
  await page.getByRole('switch', { name: /New court/ }).uncheck();
  await page.getByRole('button', { name: 'Create dataset with 1 image' }).click();
  for (let i = 0; i < 20 && calls.length < 4; i += 1) await page.waitForTimeout(100);
  assert.deepEqual([calls[3][0], calls[3][1].anonymize], ['/api/export-dataset', true]);

  await page.getByRole('button', { name: 'Settings' }).click();
  await page.getByRole('button', { name: 'Back to the previous interface' }).click();
  await page.locator('.preview-header').waitFor();
  // The old views still work on the same logic.
  state.simulation = { id: 'run', fps: 12, frames: Array.from({ length: 12 }, (_, index) => ({ file: `${index}.jpg`, timestamp: index / 12, width: 800, height: 400, ball: { x: 10 + index, y: 10, width: 8, height: 8, confidence: .8 } })), model: 'M2', video: 'x.mp4', scenes: [] };
  await page.reload();
  await page.getByRole('button', { name: 'Simulate ball tracking' }).click();
  await page.getByRole('heading', { name: 'Which section?' }).waitFor(); assert.equal(await page.getByRole('button', { name: 'Find tricky images' }).count(), 0);
  await page.getByRole('button', { name: 'Single video' }).click();
  await page.locator('.ball-tracking-workspace .ball-tracking-summary').waitFor();
  await page.getByRole('button', { name: 'Test models' }).click(); await page.locator('.benchmark-workspace .ranking-card').first().waitFor();
  assert.deepEqual(errors, []);
  console.log('steps-ui ok');
} finally { await browser.close(); server.close(); }
