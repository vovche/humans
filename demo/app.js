import { AvatarLibrary, DEFAULTS } from '../babylon/avatar-babylon.js';
import { Car } from '../babylon/car-babylon.js';
import { Ride } from '../babylon/ride-babylon.js';
import { t, name, getLang, setLang, applyStatic } from './i18n.js';
const B = BABYLON,
  $ = (i) => document.getElementById(i),
  engine = new B.Engine($('c'), true, { adaptToDeviceRatio: devicePixelRatio <= 2 }),
  scene = new B.Scene(engine);
const css = (v) => {
  const d = document.createElement('canvas').getContext('2d'),
    p = document.createElement('i');
  p.style.color = `var(${v})`;
  document.body.append(p);
  d.fillStyle = getComputedStyle(p).color;
  p.remove();
  d.fillRect(0, 0, 1, 1);
  const q = d.getImageData(0, 0, 1, 1).data;
  return new B.Color3(q[0] / 255, q[1] / 255, q[2] / 255);
};
const cam = new B.ArcRotateCamera('cam', Math.PI / 2 - 0.4, 1.36, 3.6, new B.Vector3(0, 0.95, 0), scene);
cam.attachControl($('c'), true);
Object.assign(cam, {
  minZ: 0.05,
  lowerRadiusLimit: 0.55,
  upperRadiusLimit: 14,
  upperBetaLimit: 1.54,
  wheelDeltaPercentage: 0.01,
  pinchDeltaPercentage: 0.004,
  panningSensibility: 0,
  fov: 0.7,
});
const sky = new B.HemisphericLight('sky', new B.Vector3(0, 1, 0.4), scene);
sky.intensity = 1.15;
sky.groundColor.set(0.5, 0.42, 0.36);
const sun = new B.DirectionalLight('sun', new B.Vector3(-0.5, -1, -0.7), scene);
sun.intensity = 2.6;
sun.shadowMinZ = 1;
sun.shadowMaxZ = 24;
Object.assign(sun, { autoUpdateExtends: false, orthoLeft: -4.5, orthoRight: 4.5, orthoTop: 4.5, orthoBottom: -4.5 });
const rim = new B.DirectionalLight('rim', new B.Vector3(0.7, -0.4, 0.8), scene);
rim.intensity = 1;
Object.assign(scene.imageProcessingConfiguration, { toneMappingEnabled: true, toneMappingType: 1 });
const ground = B.MeshBuilder.CreateGround('ground', { width: 140, height: 140 }, scene),
  gm = new B.BackgroundMaterial('g', scene);
gm.imageProcessingConfiguration = new B.ImageProcessingConfiguration();
gm.useRGBColor = false;
gm.shadowLevel = 0.35;
ground.material = gm;
ground.receiveShadows = true;
scene.fogMode = 3;
scene.fogStart = 16;
scene.fogEnd = 42;
const paint = () => {
  const k = css('--bg');
  scene.clearColor = k.toColor4(1);
  scene.fogColor = k;
  const q = k.toLinearSpace();
  gm.primaryColor = new B.Color3(q.r * 0.74, q.g * 0.72, q.b * 0.7);
};
paint();
new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme:dark)').addEventListener('change', paint);
const shadow = new B.ShadowGenerator(2048, sun);
shadow.filter = B.ShadowGenerator.FILTER_NONE;
shadow.bias = 0.0025;
shadow.normalBias = 0.012;
const lib = new AvatarLibrary(B, scene);
const WHO = ['man', 'woman', 'girl', 'boy'],
  TABS = ['move', 'hair', 'wear', 'gear', 'face', 'make', 'car', 'anat'];
// An outfit replaces every garment and accessory; hair changes only where an outfit names it (Everyday restores it).
const NOTHING = { outer: null, gloves: null, neck: null, mask: null, glasses: null, hat: null, back: null, bag: null };
const own = (o) =>
  Object.fromEntries(['top', 'outer', 'bottom', 'shoes', 'hat', 'glasses', 'hair'].map((s) => [s, o[s]]));
const HERO = {
  man: ['#26262e', '#f0b83c'],
  woman: ['#1f4e9e', '#c33a2a'],
  girl: ['#7a4a8c', '#f0b83c'],
  boy: ['#2b5fa8', '#c33a2a'],
};
const FUN = Object.fromEntries(
  WHO.map((w) => {
    const [a, b] = HERO[w];
    return [
      w,
      {
        street: {
          top: { id: 'oversize', color: '#3f8f6b', color2: '#ffffff', print: '67' },
          bottom: { id: 'baggy', color: '#5a7aa8' },
          shoes: { id: 'sneakers', color: '#f2f0ea', color2: '#3f8f6b' },
          hat: { id: 'beanie', color: '#f0b83c', color2: '#f0b83c' },
          neck: w === 'man' || w === 'woman' ? { id: 'chain', color: '#e6b84a' } : null,
          bag: { id: 'shopper', color: '#e9dcc0', color2: '#e9dcc0', print: 'capy' },
        },
        hero: {
          top: {
            id: 'herosuit',
            color: a,
            print: { id: 'hero67', color: b, color2: b === '#f0b83c' ? '#c33a2a' : '#f0b83c' },
          },
          bottom: { id: 'leggings', color: a },
          shoes: { id: 'boots', color: b },
          gloves: { id: 'gauntlets', color: b, color2: b },
          mask: { id: 'domino', color: b },
          back: { id: 'cape', color: b, color2: b === '#f0b83c' ? '#c33a2a' : '#f0b83c' },
        },
        anime: {
          hair: { id: 'spiky', color: { man: '#e9e6ef', woman: '#e88fb0', girl: '#f0b83c', boy: '#3f6fb5' }[w] },
          top: { id: 'tank', color: '#2b2b30', color2: '#2b2b30' },
          outer: {
            id: 'haori',
            color: { man: '#8c2f2a', woman: '#1f4e79', girl: '#7a4a8c', boy: '#2f6b52' }[w],
            color2: '#e9e6df',
            pattern: { id: 'waves', color: '#e9e6df' },
          },
          bottom: { id: 'baggy', color: '#2b2b30' },
          shoes: { id: 'boots', color: '#2b2b30' },
          neck: { id: 'scarf', color: '#c33a2a', color2: '#e9e6df' },
          gloves: { id: 'fingerless', color: '#2b2b30', color2: '#c33a2a' },
        },
        gamer: {
          top: { id: 'hoodie', color: '#7a4a8c', color2: '#ffffff', print: 'afk' },
          bottom: { id: 'sweatpants', color: '#2b2b30' },
          shoes: { id: 'sneakers', color: '#e0567a', color2: '#ffffff' },
          hat: { id: 'headphones', color: '#e9e6df', color2: '#e0567a' },
          back: { id: 'catpack', color: '#e0567a', color2: '#2b2b30', print: { id: 'gg' } },
        },
      },
    ];
  }),
);
const UNIFORM = {
  man: {},
  woman: {},
}; // adults only
for (const w of ['man', 'woman']) {
  UNIFORM[w] = {
    soldier: {
      top: { id: 'combat_shirt', color: '#ffffff', pattern: 'mm14' },
      outer: { id: 'vest', color: '#7b6a4c', color2: '#5e5238' },
      bottom: { id: 'cargo', color: '#ffffff', pattern: 'mm14' },
      shoes: { id: 'boots', color: '#6b5a40', color2: '#3b3226' },
      gloves: { id: 'fingerless', color: '#3b3226', color2: '#3b3226' },
      hat: { id: 'combat_helmet', color: '#6a7447', color2: '#4a4a36' },
      back: { id: 'backpack', color: '#6b5a40', color2: '#3b3226' },
    },
    police: {
      top: { id: 'shirt', color: '#8fa7bf', color2: '#ffffff' },
      outer: {
        id: 'vest',
        color: '#16233a',
        color2: '#16233a',
        print: { text: 'ПОЛІЦІЯ', color: '#ffffff', color2: '#16233a' },
      },
      bottom: { id: 'cargo', color: '#16233a' },
      shoes: { id: 'boots', color: '#15151a', color2: '#15151a' },
      hat: { id: 'cap', color: '#16233a', color2: '#16233a' },
      neck: { id: 'tie', color: '#16233a', color2: '#16233a' },
    },
  };
}
const BEACH = {
  woman: {
    summer: {
      top: { id: 'croptop', color: '#f0b83c' },
      bottom: { id: 'shorts', color: '#2f4468' },
      shoes: { id: 'sneakers', color: '#f2f0ea' },
    },
    beach: { top: { id: 'bikini', color: '#c33a2a' }, bottom: { id: 'bikini', color: '#c33a2a' }, shoes: null },
    swim: { top: { id: 'swimsuit', color: '#1f4e79' }, bottom: null, shoes: null },
  },
  man: {
    beach: { top: null, bottom: { id: 'trunks', color: '#c33a2a' }, shoes: null },
    swim: { top: null, bottom: { id: 'swimbriefs', color: '#1f4e79' }, shoes: null },
  },
}; // adults only
const PRESETS = Object.fromEntries(
  WHO.map((w) => [w, { everyday: own(DEFAULTS[w]), ...FUN[w], ...BEACH[w], ...UNIFORM[w] }]),
);
const PLAIN = { print: null, printBack: null, pattern: null };
const dress = (p) => {
  const q = { ...NOTHING, ...p };
  for (const s of ['top', 'outer', 'bottom', 'back', 'bag']) if (q[s]) q[s] = { ...PLAIN, ...q[s] };
  return set(q);
};
const GROUPS = [
  [
    'locomotion',
    [
      'idle',
      'walk',
      'run',
      'sneak',
      'crawl',
      'jump',
      'duck',
      'squat',
      'jumping_jacks',
      'sit_stand',
      'kick_ball',
      'get_up',
      'fall_back',
      'get_up_back',
      'fall_front',
      'get_up_front',
      'swim_idle',
      'swim',
      'swim_fast',
    ],
  ],
  ['fight', ['boxing', 'punch', 'kick', 'guard', 'block', 'hit_head', 'hit_body', 'knockdown']],
  [
    'gestures',
    [
      'wave',
      'wave_both',
      'point',
      'thumbs_up',
      'clap',
      'come_here',
      'stop',
      'nod_yes',
      'shake_no',
      'shrug',
      'salute',
      'facepalm',
      'think',
      'cheer',
      'bow',
      'peace',
      'talk',
      'six_seven',
    ],
  ],
  ['dances', ['dance_salsa', 'dance_lambada', 'dance_charleston', 'dance_chicken', 'dance_moonwalk']],
  ['boat', ['boat_board', 'row', 'boat_exit']],
  ['climbing', ['ladder_climb']],
  ['food', ['eat_bite', 'eat_bowl', 'drink']],
  ['custody', ['sit_bench', 'sit_eat', 'lie_bunk', 'rub_wrists']],
];
const SKINS = ['#f3cdb8', '#e8b799', '#d9a07c', '#bd8159', '#96603f', '#6d432c', '#4b2d20'],
  HAIRS = ['#15100e', '#3a2416', '#6b4024', '#a4622f', '#d2a35c', '#8c2f1c', '#8d8a88', '#3f6fb5'];
let who = 'woman',
  tab = 'move',
  man = null,
  npc = null,
  car = null,
  ride = null,
  roam = false, // ride round in a circle until the ground is tapped
  anat = null,
  layer = 'skin',
  target = null,
  busy = true,
  look = {},
  focus = null;
let said = 'loading';
const say = (k) => {
  said = k;
  $('info').firstChild.textContent = k ? t(k) : '';
};
const el = (t, p = {}, ...k) => {
  const e = document.createElement(t);
  for (const a in p) a in e ? (e[a] = p[a]) : e.setAttribute(a, p[a]);
  e.append(...k);
  return e;
};
const btn = (t, on, f, p = {}) => {
  const b = el('button', { textContent: t, onclick: f, ...p });
  b.setAttribute('aria-pressed', !!on);
  return b;
};
const guard =
  (f) =>
  async (...a) => {
    try {
      await f(...a);
    } catch (e) {
      console.error(e);
      say('loadError');
    }
  };
const set = guard(async (c) => {
  await man.set(c);
  look[who] = man.config;
  shadows();
});
function shadows() {
  const L = [];
  for (const h of [man, npc, anat]) if (h) L.push(...h.meshes.filter((m) => m.isEnabled()));
  if (car) L.push(...car.meshes.filter((m) => !m.material?.name.includes('glass')));
  if (ride) L.push(...ride.meshes);
  shadow.getShadowMap().renderList = L;
  sun._markMeshesAsLightDirty();
}
function items(slot, none = t('none')) {
  const c = man.config[slot]?.id;
  return [
    ...(none ? [btn(none, !c, () => set({ [slot]: null }).then(draw))] : []),
    ...(slot === 'hair' ? [btn(name('buzz'), c === 'buzz', () => set({ hair: { id: 'buzz' } }).then(draw))] : []),
    ...Object.keys(man.options[slot]).map((k) =>
      btn(name(k), c === k, () =>
        set({ [slot]: { ...(man.config[slot] ?? { color: PAL[(Math.random() * PAL.length) | 0] }), id: k } }).then(
          draw,
        ),
      ),
    ),
  ];
}
/** Controls for the artwork on an item: ready prints, own text, pattern */
function art(slot, c) {
  const it = c[slot],
    out = [];
  if (!it) return out;
  const O = man.options,
    where = [];
  if (O['print_' + slot]?.[it.id]) where.push('print');
  if (O['printback_' + slot]?.[it.id]) where.push(slot === 'top' ? 'printBack' : 'print');
  for (const k of new Set(where)) {
    const cur = typeof it[k] === 'string' ? { id: it[k] } : it[k],
      put = (v) => set({ [slot]: { [k]: v && { ...(cur ?? {}), ...v } } });
    out.push(
      ...sec(
        t('slot.' + slot) + ': ' + t(k).toLowerCase(),
        btn(t('none'), !cur, () => put(null).then(draw)),
        ...O.prints.map((p) =>
          btn(t('print.' + p), cur?.id === p && !cur.text, () => put({ id: p, text: null }).then(draw)),
        ),
        el('input', {
          type: 'text',
          id: `${slot}-${k}-text`,
          maxLength: 24,
          value: cur?.text ?? '',
          placeholder: t('printText'),
          ariaLabel: t('printText'),
          oninput: (e) => soon(() => put(e.target.value.trim() ? { text: e.target.value } : null)),
        }),
        ...(cur
          ? [
              color(
                `${slot}-${k}-a`,
                cur.color ?? '#ffffff',
                (v) => soon(() => put({ color: v })),
                t(k) + ': ' + t('colorOf'),
              ),
              color(
                `${slot}-${k}-b`,
                cur.color2 ?? '#1b1b22',
                (v) => soon(() => put({ color2: v })),
                t(k) + ': ' + t('color2Of'),
              ),
            ]
          : []),
      ),
    );
  }
  if (['top', 'outer', 'bottom'].includes(slot)) {
    const cur = typeof it.pattern === 'string' ? { id: it.pattern } : it.pattern;
    out.push(
      ...sec(
        t('slot.' + slot) + ': ' + t('pattern').toLowerCase(),
        btn(t('none'), !cur, () => set({ [slot]: { pattern: null } }).then(draw)),
        ...O.patterns.map((p) =>
          btn(t('pattern.' + p), cur?.id === p, () =>
            set({ [slot]: { pattern: { ...(cur ?? {}), id: p } } }).then(draw),
          ),
        ),
        ...(cur
          ? [
              color(
                slot + '-pattern',
                cur.color ?? '#ffffff',
                (v) => soon(() => set({ [slot]: { pattern: { ...cur, color: v } } })),
                t('pattern') + ': ' + t('colorOf'),
              ),
            ]
          : []),
      ),
    );
  }
  return out;
}
const PAL = ['#c33a2a', '#2f4468', '#e9e6df', '#2b2b30', '#3f8f6b', '#f0b83c', '#7a4a8c', '#8a5a34'];
const color = (id, v, f, label) =>
  el('input', {
    type: 'color',
    id,
    value: v ?? '#888888',
    title: label,
    ariaLabel: label,
    oninput: (e) => f(e.target.value),
  });
const range = (id, label, v, min, f) =>
  el(
    'label',
    { htmlFor: id },
    label,
    el('input', { type: 'range', id, min, max: 1, step: 0.05, value: v ?? 0, oninput: (e) => f(+e.target.value) }),
  );
const sec = (title, ...k) => [el('h2', { textContent: title }), el('div', { className: 'wrap' }, ...k)];
let t0 = 0;
const soon = (f) => {
  clearTimeout(t0);
  t0 = setTimeout(f, 60);
};
fetch('package.json')
  .then((r) => r.json())
  .then((j) => ($('ver').textContent = 'v' + j.version))
  .catch(() => {});
$('lang').onclick = () => {
  setLang(getLang() === 'en' ? 'uk' : 'en');
  applyStatic();
  say(said);
  draw();
};
applyStatic();
function draw() {
  for (const [r, L, v, f] of [
    ['who', WHO, who, switchTo],
    [
      'tabs',
      TABS,
      tab,
      (k) => {
        tab = k;
        focus = k === 'face' || k === 'make' || k === 'hair';
        if (k !== 'anat') setLayer('skin');
        draw();
      },
    ],
  ])
    $(r).replaceChildren(
      ...L.map((k) => btn(t(r + '.' + k), k === v, () => !busy && f(k), { disabled: busy && r === 'who' })),
    );
  const y = $('body'),
    c = man?.config;
  if (!man || !c.skin) {
    y.replaceChildren();
    return;
  }
  const O = man.options,
    K = [],
    child = who === 'girl' || who === 'boy';
  if (tab === 'move') {
    for (const [g, L] of GROUPS) {
      const a = L.filter((k) => man.clips.includes(k));
      if (a.length)
        K.push(...sec(t(g), ...a.map((k) => btn(name(k), man.clip === k, () => play(k), { 'data-clip': k }))));
    }
  }
  if (tab === 'hair') {
    K.push(...sec(t('hairstyle'), ...items('hair', t('bald'))));
    K.push(
      ...sec(
        t('color'),
        ...HAIRS.map((h) => {
          const b = btn('', c.hair?.color === h, () => set({ hair: { color: h } }).then(draw), {
            className: 'sw',
            ariaLabel: t('hairColor') + ' ' + h,
          });
          b.style.cssText = `background:${h};--c:${h}`;
          return b;
        }),
        color('hc', c.hair?.color, (v) => c.hair && soon(() => set({ hair: { color: v } })), t('customHairColor')),
      ),
    );
    K.push(
      ...sec(
        t('brows'),
        ...O.brows.map((k) => btn(name(k), c.brows?.id === k, () => set({ brows: { id: k } }).then(draw))),
      ),
    );
    if (!child)
      K.push(
        ...sec(
          t('beard'),
          btn(t('none'), !c.beard, () => set({ beard: null }).then(draw)),
          ...O.beard.map((k) =>
            btn(name(k), c.beard?.id === k, () => set({ beard: { id: k, amount: 0.9 } }).then(draw)),
          ),
        ),
      );
  }
  if (tab === 'wear')
    K.push(
      ...sec(
        t('presets'),
        ...Object.entries(PRESETS[who]).map(([k, p]) => btn(t('preset.' + k), false, () => dress(p).then(draw))),
      ),
    );
  if (tab === 'wear' || tab === 'gear')
    for (const s of tab === 'wear'
      ? ['top', 'outer', 'bottom', 'shoes']
      : ['bag', 'back', 'gloves', 'neck', 'mask', 'glasses', 'hat']) {
      const onepiece = c.top && O.top[c.top.id]?.onepiece,
        noNone = s === 'top' ? who !== 'man' : s === 'bottom' && !onepiece;
      K.push(
        ...sec(
          t('slot.' + s),
          ...items(s, noNone ? null : t('none')),
          ...(c[s]
            ? [
                color(
                  s + '1',
                  c[s].color ?? '#15120f',
                  (v) => soon(() => set({ [s]: { color: v } })),
                  t('slot.' + s) + ': ' + t('colorOf'),
                ),
                ...(s !== 'glasses' && s !== 'bottom'
                  ? [
                      color(
                        s + '2',
                        c[s].color2 ?? c[s].color,
                        (v) => soon(() => set({ [s]: { color2: v } })),
                        t('slot.' + s) + ': ' + t('color2Of'),
                      ),
                    ]
                  : []),
                ...(s === 'glasses'
                  ? [
                      btn(t('darkLenses'), !!c.glasses.lens, () =>
                        set({ glasses: { lens: c.glasses.lens ? null : '#16181c' } }).then(draw),
                      ),
                    ]
                  : []),
              ]
            : []),
        ),
        ...art(s, c),
      );
    }
  if (tab === 'face') {
    K.push(
      ...sec(
        t('expression'),
        btn(t('calm'), !Object.keys(c.expression ?? {}).length, () => {
          man.setExpression({});
          draw();
        }),
        ...['smile', 'sad', 'angry', 'surprise', 'pucker'].map((k) =>
          btn(name(k), c.expression?.[k], () => {
            man.setExpression({ [k]: 1 });
            draw();
          }),
        ),
      ),
    );
    K.push(el('h2', { textContent: t('features') }));
    const g = el('div', { id: 'sl' });
    for (const k of O.face)
      g.append(
        range('f-' + k, name(k), c.face?.[k], k === 'african' || k === 'asian' || k === 'age' ? 0 : -1, (v) =>
          soon(() => set({ face: { [k]: v } })),
        ),
      );
    K.push(
      g,
      ...sec(
        '',
        btn(t('randomFace'), 0, () => {
          const f = {};
          for (const k of O.face)
            f[k] =
              k === 'age'
                ? 0
                : k === 'african' || k === 'asian'
                  ? Math.random() < 0.4
                    ? Math.random()
                    : 0
                  : +((Math.random() + Math.random() - 1) * 0.9).toFixed(2);
          set({ face: f }).then(draw);
        }),
        btn(t('reset'), 0, () => {
          const f = {};
          for (const k of O.face) f[k] = 0;
          set({ face: f }).then(draw);
        }),
      ),
    );
  }
  if (tab === 'make') {
    K.push(
      ...sec(
        t('skin'),
        ...SKINS.map((h) => {
          const b = btn('', c.skin === h, () => set({ skin: h }).then(draw), {
            className: 'sw',
            ariaLabel: t('skinColor') + ' ' + h,
          });
          b.style.cssText = `background:${h};--c:${h}`;
          return b;
        }),
        color('sk', c.skin, (v) => soon(() => set({ skin: v })), t('customSkinColor')),
      ),
    );
    K.push(
      ...sec(
        t('eyesLips'),
        color('ey', c.eyes, (v) => soon(() => set({ eyes: v })), t('eyeColor')),
        color('lp', c.lips?.color, (v) => soon(() => set({ lips: { color: v } })), t('lipColor')),
      ),
    );
    const g = el('div', { id: 'sl' });
    for (const k of ['lips', 'freckles', ...(child ? [] : ['blush', 'eyeshadow', 'eyeliner', 'wrinkles'])])
      g.append(range('m-' + k, t('amount.' + k), c[k]?.amount, 0, (v) => soon(() => set({ [k]: { amount: v } }))));
    for (const k of O.body)
      g.append(range('b-' + k, name(k), c.body?.[k], -1, (v) => soon(() => set({ body: { [k]: v } }))));
    K.push(g);
  }
  if (tab === 'car') {
    const riding = onRide();
    K.push(
      ...sec(
        t('vehicles'),
        ...['motorcycle', 'bicycle', 'scooter']
          .filter((k) => k !== 'motorcycle' || !child)
          .map((k) =>
            btn(t('ride.' + k), riding && ride.kind === k, () => getOn(k), {
              disabled: busy || riding || car?.driver === man,
            }),
          ),
        ...(riding ? [btn(t('getOff'), 0, getOff, { disabled: busy })] : []),
        color('rc', '#b8261a', (v) => ride && (ride.color = v), t('vehicleColor')),
      ),
    );
    if (child) K.push(el('p', { textContent: t('adultsDrive') }));
    else
      K.push(
        ...sec(
          t('scenes'),
          btn(t('carjack'), 0, () => act('jack'), { disabled: busy || riding }),
          btn(car?.driver === man ? t('getOut') : t('getIn'), 0, () => act(car?.driver === man ? 'exit' : 'enter'), {
            disabled: busy || riding,
          }),
        ),
        ...sec(
          t('carColor'),
          color('cc', '#b8261a', (v) => car && (car.color = v), t('carColor')),
        ),
      );
  }
  if (tab === 'anat')
    K.push(
      ...sec(
        t('layer'),
        ...['skin', 'muscles', 'skeleton'].map((k) => btn(t('layer.' + k), layer === k, () => setLayer(k))),
      ),
      el('p', { textContent: t(who === 'man' || who === 'woman' ? 'anat.' + who : 'anat.child') }),
    );
  y.replaceChildren(...K);
}
function play(k) {
  if (busy || car?.driver === man || onRide()) return;
  target = null;
  man.setVelocity(null);
  const loco = ['walk', 'run', 'sneak', 'crawl'].includes(k);
  man.play(k, {
    restart: true,
    then: k === 'get_up' ? 'idle' : null,
    onEnd:
      k === 'knockdown'
        ? (h) => {
            h.play('get_up', { fade: 0.35, then: 'idle' });
          }
        : null,
  });
  anat && sync();
  for (const b of $('body').querySelectorAll('[data-clip]')) b.setAttribute('aria-pressed', b.dataset.clip === k);
}
function sync() {
  if (!anat) return;
  anat.root.parent = man.root.parent;
  anat.root.position.copyFrom(man.root.position);
  anat.heading = man.heading;
}
const setLayer = guard(async (k) => {
  layer = k;
  const old = anat;
  anat = null;
  old?.dispose();
  man?._active.holder.setEnabled(k === 'skin');
  if (k !== 'skin') {
    const a = await lib.spawn(`${who}_${k}`, { clip: man.clip ?? 'idle' });
    if (layer !== k) a.dispose();
    else {
      anat = a;
      sync();
    }
  }
  shadows();
  if (tab === 'anat') draw();
});
const switchTo = guard(async (k) => {
  busy = true;
  who = k;
  draw();
  say('loading');
  const old = man;
  man = null;
  target = null;
  await setLayerOff();
  if (car && car.driver === old) car.driver = null;
  npc?.dispose();
  npc = null;
  old?.dispose();
  dropCar();
  dropRide();
  await fetchBar(k);
  man = await lib.create(k, look[k] ?? {}, { heading: 0.2 });
  busy = false;
  shadows();
  say('tapGround');
  draw();
});
async function setLayerOff() {
  layer = 'skin';
  anat?.dispose();
  anat = null;
}
async function fetchBar(k) {
  const bar = $('info').querySelector('i');
  if (fetchBar[k]) return;
  const r = await fetch(`./models/human_${k}.glb`);
  if (!r.ok) throw Error(r.status);
  const rd = r.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    n += value.length;
    bar.style.width = Math.min(100, (n / 3e7) * 100) + '%';
  }
  bar.style.width = 0;
  fetchBar[k] = 1;
}
const onRide = () => !!man && ride?.rider === man;
function dropRide() {
  ride?.dispose();
  ride = null;
  roam = false;
}
function dropCar() {
  npc?.dispose();
  npc = null;
  car?.dispose();
  car = null;
}
const getOn = guard(async (kind) => {
  if (busy || onRide()) return;
  busy = true;
  draw();
  target = null;
  man.setVelocity(null);
  dropCar();
  if (ride?.kind !== kind) {
    dropRide();
    say('rideLoading');
    ride = await Ride.load(B, scene, kind, './models/');
    for (const x of ride.meshes) x.receiveShadows = true;
  }
  // it waits beside the character, on the side people get on from
  const s = kind === 'scooter' ? -1.3 : 1.5,
    a = man.heading;
  ride.heading = a;
  ride.root.position.set(man.root.position.x + s * Math.cos(a), 0, man.root.position.z - s * Math.sin(a));
  const e = ride.entryPoint(man);
  shadows();
  say('walkingToRide');
  await walkTo(e, null);
  say('');
  await ride.mount(man);
  roam = true;
  busy = false;
  say('riding');
  draw();
});
const getOff = guard(async () => {
  if (busy || !onRide()) return;
  busy = true;
  roam = false;
  target = null;
  draw();
  ride.speed = ride.steer = 0;
  await ride.dismount();
  busy = false;
  say('tapGround');
  draw();
});
/** Steer to the tapped spot, or keep circling */
function pilot() {
  const top = { motorcycle: 7.5, bicycle: 4.2, scooter: 4 }[ride.kind] * (ride.size ?? 1),
    base = ride.info.wheelbase[ride.kind] * (ride.size ?? 1);
  if (target) {
    roam = false;
    const p = ride.root.position,
      dx = target.x - p.x,
      dz = target.z - p.z,
      l = Math.hypot(dx, dz),
      q = Math.atan2(dx, dz) - ride.heading,
      e = Math.atan2(Math.sin(q), Math.cos(q));
    if (l < 0.9) {
      target = null;
      return;
    }
    ride.steer = l < 3.5 && Math.abs(e) > 1.2 ? 0 : Math.max(-0.5, Math.min(0.5, e * 0.8)); // too close to turn: ride past first
    pace += (Math.min(top, 0.9 + l * 0.7) * (Math.abs(e) > 0.8 ? 0.6 : 1) - pace) * soft(3);
  } else if (roam) {
    ride.steer = Math.atan(base / (ride.kind === 'motorcycle' ? 6.5 : 4.2));
    pace += (top * 0.72 - pace) * soft(1.8);
  } else {
    pace *= 1 - soft(6);
    ride.steer *= 1 - soft(6);
    if (pace < 0.1) pace = 0;
  }
  ride.speed = pace;
}
let pace = 0;
const soft = (rate) => 1 - Math.exp(-Math.min(0.1, engine.getDeltaTime() / 1000) * rate); // the same feel at any frame rate
const act = guard(async (m) => {
  if (busy || onRide()) return;
  busy = true;
  draw();
  await setLayer('skin');
  target = null;
  man.setVelocity(null);
  dropRide();
  if (!car) {
    say('carLoading');
    car = await Car.load(B, scene, './models/');
    for (const x of car.meshes) x.receiveShadows = true;
    car.root.position.set(man.root.position.x + 1.2, 0, man.root.position.z - 2.2);
    car.heading = 0.9;
  }
  if (m === 'jack') {
    if (car.driver === man) await car.exit();
    if (npc && car.driver !== npc) {
      npc.dispose();
      npc = null;
    }
    if (!npc) {
      const o = who === 'man' ? 'woman' : 'man';
      say('driverLoading');
      await fetchBar(o);
      npc = await lib.create(o, {
        hair: { id: o === 'man' ? 'crop' : 'ponytail' },
        top: { id: 'hoodie', color: PAL[(Math.random() * PAL.length) | 0] },
      });
      car.seat(npc);
    }
  }
  shadows();
  if (m === 'exit') {
    await car.exit();
  } else {
    say('walkingToCar');
    await walkTo(car.entryPoint(man, m === 'jack' ? 'carjack_player' : 'car_enter'));
    say(m === 'jack' ? 'myCar' : '');
    if (m === 'jack') {
      npc.setExpression({ surprise: 1 });
      man.setExpression({ angry: 1 });
      await car.carjack(man, npc, {
        onNpcFree: (n) => {
          n.setExpression({ angry: 0.8 });
          n.play('shake_no');
        },
      });
      man.setExpression({});
    } else {
      if (npc) {
        npc.dispose();
        npc = null;
      }
      car.driver = null;
      await car.enter(man);
    }
  }
  busy = false;
  shadows();
  say(car.driver === man ? 'driving' : 'tapGround');
  draw();
});
function walkTo(e, around = car) {
  return new Promise((ok) => {
    const p = man.root.position,
      t = performance.now();
    // go around the car instead of through it
    const q = [],
      M = around?.root.computeWorldMatrix(true),
      L = M && B.Vector3.TransformCoordinates(p, B.Matrix.Invert(M)),
      W = (x, z) => B.Vector3.TransformCoordinates(new B.Vector3(x, 0, z), M);
    if (L && L.x > -1.3) {
      const s = L.z > 0 ? 3 : -3;
      if (L.x > 1) q.push(W(1.7, s));
      q.push(W(-1.9, s));
    }
    q.push(e.position);
    const o = scene.onBeforeRenderObservable.add(() => {
      const d = q[0].subtract(p);
      d.y = 0;
      const l = d.length();
      if (l < (q.length > 1 ? 0.4 : 0.06) || performance.now() - t > 15000) {
        q.shift();
        if (!q.length || performance.now() - t > 15000) {
          scene.onBeforeRenderObservable.remove(o);
          man.setVelocity(null);
          p.copyFrom(e.position);
          turn();
        }
        return;
      }
      man.setVelocity(d.scale((l > 2.2 || q.length > 1 ? 3 : Math.max(0.5, Math.min(1.4, l * 2))) / l));
    });
    const turn = () => {
      const h0 = man.heading,
        d = Math.atan2(Math.sin(e.heading - h0), Math.cos(e.heading - h0));
      let k = 0;
      const o = scene.onBeforeRenderObservable.add(() => {
        k = Math.min(1, k + engine.getDeltaTime() / 260);
        man.heading = h0 + d * k;
        if (k >= 1) {
          scene.onBeforeRenderObservable.remove(o);
          ok();
        }
      });
    };
  });
}
scene.onPointerObservable.add((p) => {
  if (p.type !== B.PointerEventTypes.POINTERTAP || !man || busy || car?.driver === man) return;
  const h = scene.pick(scene.pointerX, scene.pointerY, (m) => m === ground);
  if (h.hit && h.pickedPoint.length() < 30) target = h.pickedPoint;
});
scene.onBeforeRenderObservable.add(() => {
  if (!man) return;
  const p = man.root.getAbsolutePosition();
  if (onRide()) {
    if (!busy) pilot();
  } else if (target && !busy) {
    const d = target.subtract(p);
    d.y = 0;
    const l = d.length();
    if (l < 0.12) {
      target = null;
      man.setVelocity(null);
    } else man.setVelocity(d.scale((l > 3 ? 3 : Math.min(1.35, 0.5 + l)) / l));
  }
  if (anat) {
    sync();
    if (anat.clip !== man.clip) anat.play(man.clip, { loop: true });
    anat.time = man.time;
    anat.speed = 0;
  }
  const inCar = !!car && man.root.parent === car.root,
    h = man._active?.info.height ?? 1.6,
    H = focus && !man.root.parent ? h * 0.93 : h * 0.54,
    q = 1 - Math.exp(-Math.min(0.1, engine.getDeltaTime() / 1000) * 7);
  let cx = p.x,
    cz = p.z;
  if (inCar) {
    const w = B.Vector3.TransformCoordinates(new B.Vector3(-1.2, 0, -0.3), car.root.getWorldMatrix());
    cx = w.x;
    cz = w.z;
  }
  cam.target.x += (cx - cam.target.x) * q;
  cam.target.z += (cz - cam.target.z) * q;
  cam.target.y += (H - cam.target.y) * q;
  const want = inCar ? 5.6 : man.root.parent ? (4.4 * h) / 1.7 : focus ? (0.95 * h) / 1.7 + 0.15 : (zoom * h) / 1.7;
  if (want !== lastWant) {
    aim = want;
    lastWant = want;
  }
  if (aim) {
    cam.radius += (aim - cam.radius) * 0.08;
    if (Math.abs(cam.radius - aim) < 0.02) aim = 0;
  }
  sun.position.set(cam.target.x + 4.5, 9, cam.target.z + 6.3);
});
let zoom = 3.1,
  lastWant = 0,
  aim = 0;
$('c').addEventListener('wheel', () => (aim = 0), { passive: true });
$('c').addEventListener('pointerdown', (e) => {
  if (!e.isPrimary) aim = 0;
});
engine.runRenderLoop(() => scene.render());
const ro = new ResizeObserver(() => {
  engine.resize();
  const s = $('stage');
  cam.fov = s.clientWidth < s.clientHeight ? 0.85 : 0.7;
});
ro.observe($('stage'));
window.__d = {
  get man() {
    return man;
  },
  get ride() {
    return ride;
  },
  getOn,
  getOff,
  get car() {
    return car;
  },
  get busy() {
    return busy;
  },
  cam,
  act,
  engine,
};
switchTo(who);
