// Fast checks without a browser or dependencies: node --test tools/check.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { CHARACTERS, ADULTS, ADULT_ONLY_ITEMS, ADULT_ONLY_CLIPS, glb, info, root } from './lib.mjs';
import { DEFAULTS } from '../babylon/avatar-babylon.js';
import { TEXT, NAMES, detectLang } from '../demo/i18n.js';

const catalog = JSON.parse(readFileSync(root + 'catalog.json', 'utf8'));

test('every model listed in the catalog is a complete GLB', () => {
  for (const c of Object.values(catalog.characters))
    for (const f of [c.model, ...c.variants]) {
      assert.ok(glb(f).animations.length, f);
      assert.ok(statSync(root + f).size < 50e6, `${f} is over GitHub's 50 MB warning size`);
    }
});

test('items and clips in each GLB match its JSON', () => {
  for (const c of CHARACTERS) {
    const g = glb(`models/human_${c}.glb`),
      i = info(c),
      x = g.nodes.map((n) => n.extras).filter(Boolean);
    for (const [slot, items] of Object.entries(i.items))
      for (const id of Object.keys(items))
        assert.ok(
          x.some((e) => e.slot === slot && e.item === id),
          `${c}: ${slot} ${id}`,
        );
    assert.deepEqual(g.animations.map((a) => a.name).sort(), Object.keys(i.clips).sort());
  }
});

test('children have no swimwear, no torso mesh, and no fight or car clips', () => {
  for (const c of CHARACTERS.filter((c) => !ADULTS.includes(c))) {
    const i = info(c),
      ids = Object.values(i.items).flatMap((o) => Object.keys(o));
    for (const id of ADULT_ONLY_ITEMS) assert.ok(!ids.includes(id), `${c} has ${id}`);
    for (const k of ADULT_ONLY_CLIPS) assert.ok(!(k in i.clips), `${c} has clip ${k}`);
    const slots = glb(`models/human_${c}.glb`).nodes.map((n) => n.extras?.slot);
    for (const s of ['chest', 'belly', 'hips']) assert.ok(!slots.includes(s), `${c} has ${s}`);
    assert.ok(i.items.base.top && i.items.base.bottom, `${c} needs a base layer`);
  }
});

test('every vehicle has its files and the clips its riders need', () => {
  const v = JSON.parse(readFileSync(root + 'models/vehicles.json', 'utf8'));
  for (const kind of ['bicycle', 'motorcycle', 'scooter']) {
    const names = glb(`models/${kind}.glb`).nodes.map((n) => n.name);
    for (const n of ['steer', 'wheel_f', 'wheel_r', ...(kind === 'bicycle' ? ['crank', 'pedal_l', 'pedal_r'] : [])])
      assert.ok(names.includes(n), `${kind}: ${n}`);
    assert.ok(v.wheel_radius[kind] && v.wheelbase[kind]);
  }
  for (const c of CHARACTERS) {
    assert.ok(v.fit[c], c);
    for (const k of ['mount', 'dismount', 'ride_wait', 'bike_ride', 'scooter_start', 'scooter_stop', 'scooter_ride'])
      assert.ok(k in info(c).clips, `${c}: ${k}`);
  }
});

test('light models have the clips they are meant for', () => {
  for (const c of CHARACTERS) {
    assert.deepEqual(
      Object.keys(info(`${c}_mid`).clips).sort(),
      Object.keys(info(c).clips).sort(),
      `${c}_mid is stale: run tools/light_models.sh`,
    );
    for (const k of [
      'mount',
      'dismount',
      'ride_wait',
      'bike_ride',
      'scooter_start',
      'scooter_stop',
      'scooter_ride',
      'six_seven',
    ])
      assert.ok(k in info(`${c}_low`).clips, `${c}_low: ${k}`);
    assert.ok('six_seven' in info(`${c}_crowd`).clips);
    for (const v of ['mid', 'low', 'crowd'])
      if (!ADULTS.includes(c))
        for (const k of ADULT_ONLY_CLIPS) assert.ok(!(k in info(`${c}_${v}`).clips), `${c}_${v} has ${k}`);
  }
});

test('default looks use items that exist', () => {
  for (const c of CHARACTERS)
    for (const [slot, ids] of Object.entries(catalog.characters[c].items)) {
      const v = DEFAULTS[c][slot];
      if (v) assert.ok(ids.includes(v.id), `${c}: ${slot} ${v.id}`);
    }
});

test('the interface is complete in both languages', () => {
  assert.deepEqual(Object.keys(TEXT.en).sort(), Object.keys(TEXT.uk).sort());
  assert.deepEqual(Object.keys(NAMES.en).sort(), Object.keys(NAMES.uk).sort());
  const ids = Object.values(catalog.characters).flatMap((c) => [
    ...Object.values(c.items).flat(),
    ...c.face,
    ...c.body,
    ...c.expressions,
  ]);
  for (const id of new Set(ids)) assert.ok(NAMES.en[id], `no label for ${id}`);
  for (const p of catalog.prints) assert.ok(TEXT.en['print.' + p], `no label for print ${p}`);
  for (const p of catalog.patterns) assert.ok(TEXT.en['pattern.' + p], `no label for pattern ${p}`);
  const app = readFileSync(root + 'demo/app.js', 'utf8');
  for (const [, k] of app.matchAll(/\bt\('([\w.]+)'\)/g)) assert.ok(TEXT.en[k], `no text for ${k}`);
});

test('Ukrainian is chosen for people who list Ukrainian or Russian', () => {
  for (const l of [['uk-UA', 'en'], ['ru'], ['en-US', 'ru-RU'], ['de', 'uk']]) assert.equal(detectLang(l), 'uk');
  for (const l of [['en-US'], ['pl', 'de'], []]) assert.equal(detectLang(l), 'en');
});

test('generated files are up to date', () => {
  const files = ['catalog.json', 'schema/look.schema.json'],
    before = files.map((f) => readFileSync(root + f, 'utf8'));
  execFileSync(process.execPath, [root + 'tools/catalog.mjs']);
  files.forEach((f, i) =>
    assert.equal(readFileSync(root + f, 'utf8'), before[i], `${f} was stale: commit the new one`),
  );
});

test('links between the documents work', () => {
  for (const f of [
    'README.md',
    'README.uk.md',
    'AGENTS.md',
    'llms.txt',
    'CONTRIBUTING.md',
    'docs/API.md',
    'docs/RECIPES.md',
    'docs/PIPELINE.md',
  ]) {
    const dir = f.includes('/') ? 'docs/' : '';
    for (const [, u] of readFileSync(root + f, 'utf8').matchAll(/\]\((?!https?:|#)([^)#]+)[^)]*\)/g))
      assert.ok(existsSync(root + dir + u), `${f} -> ${u}`);
  }
});
