// Beta channel rules (app/updateChannel.ts). Run with Node 23 or newer: node tests/update-channel.mjs
import assert from 'node:assert/strict';
import { pickRelease, betaIsOver, isNewerVersion } from '../app/updateChannel.ts';
const r = (tag, prerelease = false, draft = false) => ({ tag_name: tag, prerelease, draft, html_url: 'u' + tag });
const list = [r('v0.38.6'), r('v0.39.0', true), r('v0.38.5'), r('v0.40.0', false, true)];
assert.equal(pickRelease(list, false).tag_name, 'v0.38.6');
assert.equal(pickRelease(list, true).tag_name, 'v0.39.0');
assert.equal(pickRelease([...list, r('v0.39.1')], true).tag_name, 'v0.39.1');
assert.equal(pickRelease([r('v0.39.2', true), r('v0.39.1')], true).tag_name, 'v0.39.2');
assert.equal(pickRelease([], true), null);
assert.equal(betaIsOver('0.39.1', 'stable', '0.39.0'), true);
assert.equal(betaIsOver('0.39.0', 'stable', '0.39.0'), false);
assert.equal(betaIsOver('0.39.1', 'beta', '0.39.0'), false);
assert.equal(betaIsOver('0.39.1', 'stable', null), false);
assert.equal(isNewerVersion('0.40', '0.39.9'), true);
console.log('channel logic ok');
