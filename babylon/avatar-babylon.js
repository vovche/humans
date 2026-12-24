/**
 * Customisable man, woman, girl and boy for Babylon.js.
 *
 *   const lib = new AvatarLibrary(BABYLON, scene, { models: './models/', textures: './textures/' });
 *   const eva = await lib.create('woman', { skin: '#e0ac8c', hair: { id: 'bob', color: '#3a2417' }, top: { id: 'tee', color: '#c33' } });
 *   eva.set({ face: { noseWidth: -0.4 }, glasses: { id: 'round' } });   // merge a partial change at any time
 *   eva.play('wave'); eva.setVelocity(v);                                // same animation API as Human
 *   JSON.stringify(eva.config)                                           // save and restore a look
 */
import { HumanLibrary, Human } from './human-babylon.js';
import { drawPrint, drawPattern, PRINTS, PATTERNS } from './prints.js';

export const DEFAULTS = {
  man: {
    skin: '#d9a585',
    eyes: '#5b7d96',
    lips: { color: '#b56a5e', amount: 0.5 },
    hair: { id: 'sidepart', color: '#3a2618' },
    brows: { id: 'thick' },
    beard: { id: 'stubble', amount: 0.6 },
    top: { id: 'tee', color: '#e9e6df', color2: '#e9e6df' },
    outer: null,
    bottom: { id: 'jeans', color: '#2f4468' },
    shoes: { id: 'sneakers', color: '#f2f0ea', color2: '#c8402f' },
    hat: null,
    glasses: null,
  },
  woman: {
    skin: '#e3b196',
    eyes: '#6b8f5e',
    lips: { color: '#b4483f', amount: 0.75 },
    hair: { id: 'long', color: '#5a321c' },
    brows: { id: 'arched' },
    eyeliner: { color: '#1a100c', amount: 0.8 },
    top: { id: 'shirt', color: '#d8e3ea', color2: '#ffffff' },
    outer: null,
    bottom: { id: 'jeans', color: '#24344f' },
    shoes: { id: 'flats', color: '#7d2b2b' },
    hat: null,
    glasses: null,
  },
  girl: {
    skin: '#ecbfa5',
    eyes: '#6a4a2c',
    lips: { color: '#c9776c', amount: 0.45 },
    hair: { id: 'pigtails', color: '#8a5a2e', tie: '#e0567a' },
    brows: { id: 'thin' },
    freckles: { amount: 0.5 },
    top: { id: 'longsleeve', color: '#f0b83c', color2: '#ffffff' },
    outer: null,
    bottom: { id: 'skirt', color: '#3a5a8c' },
    shoes: { id: 'sneakers', color: '#e0567a', color2: '#ffffff' },
    hat: null,
    glasses: null,
  },
  boy: {
    skin: '#e2b08f',
    eyes: '#4a6a86',
    lips: { color: '#bd7466', amount: 0.4 },
    hair: { id: 'messy', color: '#6b4426' },
    brows: { id: 'natural' },
    top: { id: 'hoodie', color: '#3f8f6b', color2: '#ffffff' },
    outer: null,
    bottom: { id: 'shorts', color: '#5a5348' },
    shoes: { id: 'sneakers', color: '#2b5fa8', color2: '#ffffff' },
    hat: null,
    glasses: null,
  },
};
export const SLOTS = [
  'top',
  'outer',
  'bottom',
  'shoes',
  'gloves',
  'neck',
  'mask',
  'glasses',
  'hat',
  'back',
  'bag',
  'hair',
];
/** Slots that need no colour rules of their own: material <slot>_a takes color, <slot>_b takes color2 */
const GEAR = { gloves: '#2b2b30', neck: '#c33a2a', mask: '#2b2b30', back: '#c33a2a', bag: '#d9c7a3' };
const clone = (o) => JSON.parse(JSON.stringify(o));
function merge(a, b) {
  for (const k in b)
    a[k] =
      b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object'
        ? merge(a[k], b[k])
        : b[k];
  return a;
}

export class AvatarLibrary extends HumanLibrary {
  constructor(BABYLON, scene, { models = './models/', textures = './textures/', textureSize = 1024 } = {}) {
    super(BABYLON, scene, models);
    this.texUrl = textures;
    this.size = textureSize;
    this._img = new Map();
    this._tex = new Map();
  }
  image(n) {
    if (!this._img.has(n))
      this._img.set(
        n,
        new Promise((ok, no) => {
          const i = new Image();
          i.onload = () => ok(i);
          i.onerror = () => {
            this._img.delete(n);
            no(new Error('texture ' + n));
          };
          i.src = `${this.texUrl}${n}.png`;
        }),
      );
    return this._img.get(n);
  }
  /** grey PNG -> canvas whose alpha is the grey level, so it can be tinted */
  async mask(n) {
    const key = 'mask:' + n;
    if (this._img.has(key)) return this._img.get(key);
    const p = (async () => {
      const i = await this.image(n),
        c = document.createElement('canvas');
      c.width = i.width;
      c.height = i.height;
      const x = c.getContext('2d', { willReadFrequently: true });
      x.drawImage(i, 0, 0);
      const d = x.getImageData(0, 0, c.width, c.height),
        a = d.data;
      for (let k = 0; k < a.length; k += 4) {
        a[k + 3] = a[k];
        a[k] = a[k + 1] = a[k + 2] = 255;
      }
      x.putImageData(d, 0, 0);
      return c;
    })();
    this._img.set(key, p);
    return p;
  }
  texture(n, { alpha = false, linear = false } = {}) {
    if (!this._tex.has(n)) {
      const t = new this.B.Texture(`${this.texUrl}${n}.png`, this.scene, { invertY: false });
      t.hasAlpha = alpha;
      t.gammaSpace = !linear;
      t.anisotropicFilteringLevel = 8;
      this._tex.set(n, t);
    }
    return this._tex.get(n);
  }
  async create(character = 'woman', config = {}, { clip = 'idle', position, heading = 0, fade = 0.25 } = {}) {
    const a = new Avatar(this, character, fade);
    if (position) a.root.position.copyFrom(position);
    a.heading = heading;
    await a.setModel(character);
    a._setup();
    await a.set(merge(clone(DEFAULTS[character]), clone(config)));
    if (a.clips.includes(clip)) a.play(clip, { fade: 0 });
    return a;
  }
}

export class Avatar extends Human {
  constructor(lib, character, fade) {
    super(lib, fade);
    this.character = character;
    this.config = {};
    this._morph = {};
    this._ver = 0;
    this._blink = 2 + Math.random() * 3;
    this._blinkOn = true;
  }
  /** What can be chosen: { top: {...}, hair: {...}, face: [...], expressions: [...], body: [...] } */
  get options() {
    const i = this._active.info;
    return {
      ...i.items,
      face: i.face,
      expressions: i.expressions,
      body: i.body,
      brows: ['natural', 'straight', 'arched', 'thick', 'thin'],
      beard: ['stubble', 'goatee', 'moustache', 'beard'],
      prints: Object.keys(PRINTS),
      patterns: Object.keys(PATTERNS),
    };
  }

  _setup() {
    this._hangObs ??= this.lib.scene.onAfterAnimationsObservable.add(() => this._hang());
    const B = this.lib.B,
      v = this._active;
    this.parts = {};
    this._mat = {};
    this._targets = {};
    for (const m of v.meshes) {
      const nd = m.metadata?.gltf?.extras ? m : m.parent,
        x = nd.metadata?.gltf?.extras;
      if (!x) continue;
      ((this.parts[x.slot] ??= {})[x.item] ??= { x, meshes: [] }).meshes.push(m);
      if (m.morphTargetManager) {
        m.morphTargetManager = m.morphTargetManager.clone();
        const mt = m.morphTargetManager;
        mt.enableTextureStorage = true;
        for (let i = 0; i < mt.numTargets; i++) {
          const t = mt.getTarget(i);
          t.influence = 0;
          (this._targets[t.name] ??= []).push(t);
        }
      }
      if (m.material) {
        const n = m.material.name;
        m.material = this._mat[n] ??= this._material(n, m.material);
      }
    }
  }
  _material(n, src) {
    const B = this.lib.B,
      m = src.clone(n + '_' + this.root.uniqueId);
    m.name = n;
    m.environmentIntensity = src.environmentIntensity;
    if (n === 'skin_head' || n === 'skin_body') {
      m.metallic = 0;
      m.subSurface.isTranslucencyEnabled = false;
      m.specularIntensity = 0.6;
      if (n === 'skin_head') {
        this._canvas = new B.DynamicTexture('face', this.lib.size, this.lib.scene, true);
        this._canvas.anisotropicFilteringLevel = 8;
        m.albedoTexture = this._canvas;
      } else m.albedoTexture = this.lib.texture('body');
    } else if (n === 'hair') {
      m.albedoTexture = this.lib.texture('hair', { alpha: true });
      m.useAlphaFromAlbedoTexture = true;
      m.transparencyMode = 1;
      m.alphaCutOff = 0.35;
      m.backFaceCulling = false;
      m.twoSidedLighting = false;
      m.specularIntensity = 0.7;
    } else if (n === 'lash') {
      m.albedoTexture = this.lib.texture('lash', { alpha: true });
      m.useAlphaFromAlbedoTexture = true;
      m.transparencyMode = 2;
      m.backFaceCulling = false;
    } else if (n === 'eye') {
      this._eye = new B.DynamicTexture('eye', 256, this.lib.scene, true);
      this._eye.wrapU = this._eye.wrapV = 0;
      m.albedoTexture = this._eye;
    } else if (n.startsWith('print')) {
      m.transparencyMode = 2;
      m.useAlphaFromAlbedoTexture = true;
      m.albedoColor = B.Color3.White();
    }
    // layered garments: pull outer layers slightly towards the camera so that skin never shows through
    const z = {
      skin_body: 0.6,
      base_a: 0.3,
      bottom_a: -0.4,
      bottom_b: -0.4,
      top_a: -1.2,
      top_b: -1.3,
      outer_a: -3,
      outer_b: -3,
      shoes_a: 0,
      hat_a: -0.6,
      gloves_a: -1.4,
      gloves_b: -1.5,
      mask_a: -1.2,
      neck_a: -3.2,
      neck_b: -3.3,
      print_top: -2,
      printback_top: -2,
      print_outer: -4,
      printback_outer: -4,
      print_bag: -1,
      printback_bag: -1,
      print_back: -1,
    }[n];
    if (z !== undefined) {
      m.zOffset = z;
      m.zOffsetUnits = z * 2;
    }
    return m;
  }
  _color(hex) {
    return this.lib.B.Color3.FromHexString(
      hex.length === 4 ? '#' + [...hex.slice(1)].map((c) => c + c).join('') : hex.slice(0, 7),
    ).toLinearSpace();
  }

  /** Merge a partial config. An item set to null is taken off. Resolves when textures are ready. */
  async set(change) {
    const c = merge(this.config, clone(change)),
      M = this._mat;
    for (const s of SLOTS) {
      if (c[s] && typeof c[s] === 'string') c[s] = { id: c[s] };
      const id = c[s]?.id;
      if (id && id !== 'buzz' && !this.parts[s]?.[id]) {
        const all = Object.keys(this.parts[s] ?? {});
        delete c[s];
        throw new Error(`Unknown ${s} "${id}". Available: ${all.join(', ')}`);
      }
    }
    const hidden = new Set();
    for (const s of SLOTS) for (const h of this.parts[s]?.[c[s]?.id]?.x.hides ?? []) hidden.add(h);
    // adults have a full torso, so only what really covers the hips or the chest is worn as a base layer
    const px = this.parts.top?.[c.top?.id]?.x,
      baseOn = {
        top: !c.top && !!this.parts.base?.top,
        bottom: c.bottom ? c.bottom.id === 'shorts' : !px?.onepiece,
        slip: c.bottom?.id === 'skirt',
      },
      short = c.top ? !!px.short : !this.parts.base?.top;
    for (const k in baseOn) if (baseOn[k]) for (const h of this.parts.base?.[k]?.x.hides ?? []) hidden.add(h);
    for (const [slot, items] of Object.entries(this.parts))
      for (const [id, it] of Object.entries(items)) {
        let on = SLOTS.includes(slot) ? c[slot]?.id === id : !hidden.has(slot);
        const [, back, owner] = /^print(back)?_(.+)$/.exec(slot) ?? [];
        if (owner) on = c[owner]?.id === id && !!this._printOf(owner, back, id);
        if (slot === 'base') on = baseOn[id];
        for (const m of it.meshes) m.setEnabled(on);
      }
    const col = (m, h) => {
      if (M[m] && h) M[m].albedoColor = this._color(h);
    };
    for (const s of ['top', 'outer', 'bottom'])
      if (c[s]) {
        col(s + '_a', c[s].color ?? '#888888');
        col(s + '_b', c[s].color2 ?? c[s].color ?? '#888888');
        const f = this.parts[s][c[s].id].x.fabric,
          a = M[s + '_a'];
        if (a) {
          a.bumpTexture = f ? this.lib.texture('fabric_' + f, { linear: true }) : null;
          if (f) a.bumpTexture.level = 0.35;
          this._pattern(s, a, c[s]);
        }
      }
    // under shorts and skirts the base layer takes their colour, so a tight pose never shows a patch of another colour
    col(
      'base_a',
      baseOn.slip || (c.bottom?.id === 'shorts' && !baseOn.top)
        ? (c.bottom.color ?? '#888888')
        : (c.base?.color ?? '#e8e6e1'),
    );
    if (c.shoes) {
      col('shoes_a', c.shoes.color ?? '#333333');
      col('shoes_b', c.shoes.color2 ?? c.shoes.color ?? '#333333');
      col('shoes_sole', c.shoes.sole ?? (c.shoes.id === 'shoes' || c.shoes.id === 'boots' ? '#2a211b' : '#eeeae0'));
      col('shoes_lace', c.shoes.lace ?? '#eeeae0');
    }
    for (const [s, d] of Object.entries(GEAR))
      if (c[s]) {
        const metal = this.parts[s][c[s].id].x.metal;
        col(s + '_a', c[s].color ?? d);
        col(s + '_a_metal', c[s].color ?? '#e6b84a');
        col(s + '_b', c[s].color2 ?? (metal ? '#c33a2a' : (c[s].color ?? d)));
      }
    for (const slot of Object.keys(this.parts)) {
      const [, back, owner] = /^print(back)?_(.+)$/.exec(slot) ?? [];
      if (owner && c[owner]) this._drawPrint(slot, this._printOf(owner, back, c[owner].id));
    }
    if (c.hat) {
      col('hat_a_metal', c.hat.color ?? '#e6b84a');
      col('hat_a', c.hat.color ?? '#444444');
      col('hat_b', c.hat.color2 ?? c.hat.color ?? '#444444');
      col('hat_c', c.hat.color2 ?? '#dddddd');
    }
    if (c.glasses) {
      col('glasses_frame', c.glasses.color ?? '#15120f');
      col('glasses_temple', c.glasses.color ?? '#15120f');
      col('glasses_lens', c.glasses.lens ?? '#dfe8ee');
      if (M.glasses_lens) M.glasses_lens.alpha = c.glasses.opacity ?? (c.glasses.lens ? 0.8 : 0.14);
    }
    if (c.hair) {
      col('hair', this._lift(c.hair.color ?? '#3a2618'));
      col('hair_tie', c.hair.tie ?? '#222222');
    }
    col('skin_body', c.skin);
    this.root.scaling.setAll(c.height ?? 1);
    this._lift_y = c.shoes ? this.parts.shoes[c.shoes.id].x.lift : 0;
    this._active.holder.position.y = this._lift_y;
    const w = { ...(c.face ?? {}), ...(c.body ?? {}) };
    for (const [k, x] of Object.entries(this._targets))
      if (!this._active.info.expressions.includes(k))
        this._setMorph(
          k,
          k === 'underHat'
            ? +(!!c.hat && !this.parts.hat[c.hat.id].x.loose)
            : k === 'underTop'
              ? +!!((c.top || c.outer) && !short)
              : k === 'underOuter'
                ? +!!c.outer
                : k === 'overOuter'
                  ? c.outer
                    ? 1
                    : ['hoodie', 'oversize'].includes(c.top?.id)
                      ? 0.6
                      : 0
                  : k === 'flow'
                    ? (this._flow ?? 0)
                    : (w[k] ?? 0),
        );
    for (const e of this._active.info.expressions) this._setMorph(e, c.expression?.[e] ?? 0);
    await this._paint();
    return this;
  }
  _lift(hex) {
    return hex;
  }
  /** What is printed on a side of an item. Tops have `print` and `printBack`; things seen only from behind use `print`. */
  _printOf(owner, back, id) {
    const o = this.config[owner];
    if (owner === 'outer' || owner === 'back') return o.print;
    return back ? (owner === 'top' ? o.printBack : o.print) : o.print;
  }
  _drawPrint(slot, print) {
    const m = this._mat[slot];
    if (!m || !print) return;
    const key = JSON.stringify(print);
    if (m._print === key) return;
    m._print = key;
    const t = (m.albedoTexture ??= this._own(new this.lib.B.DynamicTexture(slot, 512, this.lib.scene, true)));
    t.hasAlpha = true;
    t.anisotropicFilteringLevel = 8;
    drawPrint(t.getContext(), print);
    t.update(false);
  }
  _pattern(slot, m, item) {
    const p = typeof item.pattern === 'string' ? { id: item.pattern } : item.pattern;
    if (!p?.id) {
      m.albedoTexture = null;
      return;
    }
    const t = ((this._patterns ??= {})[slot] ??= this._own(
      new this.lib.B.DynamicTexture('pattern_' + slot, 512, this.lib.scene, true),
    ));
    const key = [p.id, item.color, p.color, p.scale].join();
    if (t._key !== key) {
      t._key = key;
      t.wrapU = t.wrapV = 1;
      t.uScale = t.vScale = 0.75 / (p.scale ?? 1);
      t.anisotropicFilteringLevel = 8;
      drawPattern(t.getContext(), p.id, item.color ?? '#888888', p.color ?? '#ffffff');
      t.update(false);
    }
    m.albedoTexture = t;
    m.albedoColor = this.lib.B.Color3.White();
  }
  _own(t) {
    (this._textures ??= []).push(t);
    return t;
  }
  /** Capes and scarves trail behind the movement; a bag held in the hand stays upright and swings a little. */
  _sway(dt) {
    const c = this.config,
      p = this.root.getAbsolutePosition(),
      last = (this._last ??= p.clone());
    const moved = dt > 0 ? Math.min(Math.hypot(p.x - last.x, p.z - last.z) / dt, 6) : 0;
    last.copyFrom(p);
    this._pace = (this._pace ?? 0) + (moved - (this._pace ?? 0)) * Math.min(1, dt * 4);
    this._clock = (this._clock ?? 0) + dt;
    if (this._targets.flow && (c.back || c.neck)) {
      const f = Math.min(1, this._pace / 4.2);
      this._flow = f * (0.92 + 0.12 * Math.sin(this._clock * 9)) + 0.035 * (1 + Math.sin(this._clock * 1.7));
      this._setMorph('flow', this._flow);
    }
  }
  _hang() {
    if (!this.config.bag || !this.parts?.bag?.[this.config.bag.id]?.x.held) return;
    const Q = this.lib.B.Quaternion;
    if (!this._bagNode) {
      const all = this._active.holder.getDescendants(false);
      this._bagNode = all.find((n) => n.name === 'LeftBag');
      this._bagChain = [];
      for (let n = this._bagNode?.parent; n && n.name !== 'character' && n.name !== '__root__'; n = n.parent)
        this._bagChain.unshift(n);
    }
    if (!this._bagNode) return;
    const q = Q.Identity();
    for (const n of this._bagChain) if (n.rotationQuaternion) q.multiplyInPlace(n.rotationQuaternion);
    const a = Math.min(this._pace ?? 0, 4);
    const swing = Q.RotationAxis(this.lib.B.Axis.X, (0.05 + 0.05 * a) * Math.sin((this._clock ?? 0) * (1.6 + a * 2.2)));
    this._bagNode.rotationQuaternion = Q.Inverse(q).multiply(swing);
  }
  _dark(hex, k) {
    const n = parseInt(hex.slice(1), 16);
    return (
      '#' +
      [n >> 16, (n >> 8) & 255, n & 255]
        .map((v) =>
          Math.round(v * k)
            .toString(16)
            .padStart(2, '0'),
        )
        .join('')
    );
  }
  _setMorph(k, x) {
    for (const t of this._targets[k] ?? []) if (t.influence !== x) t.influence = x;
  }
  /** Smoothly change the expression: setExpression({ smile: 0.8 }). Missing names go back to 0. */
  setExpression(e = {}, seconds = 0.25) {
    this._ex = { from: { ...(this.config.expression ?? {}) }, to: e, t: 0, d: Math.max(seconds, 1e-3) };
    this.config.expression = { ...e };
    return this;
  }

  async _paint() {
    const c = this.config,
      ver = ++this._ver,
      n = this.lib.size,
      hair = c.hair?.color ?? c.brows?.color ?? '#3a2618',
      L = [];
    const add = (m, color, amount) => {
      if (amount > 0) L.push([this.lib.mask(m), color, amount]);
    };
    add('blush', c.blush?.color ?? '#d8605c', c.blush?.amount ?? 0);
    add('freckles', c.freckles?.color ?? '#8a5232', c.freckles?.amount ?? 0);
    add('wrinkles', '#5a3024', c.wrinkles?.amount ?? Math.max(0, c.face?.age ?? 0) * 0.45);
    add('lips', c.lips?.color ?? '#b56a5e', c.lips?.amount ?? 0.5);
    add('eyeshadow', c.eyeshadow?.color ?? '#6a4a6a', c.eyeshadow?.amount ?? 0);
    add('eyeliner', c.eyeliner?.color ?? '#140c0a', c.eyeliner?.amount ?? 0.25);
    if (c.hair) add('scalp', this._dark(hair, 0.62), c.hair.id === 'buzz' ? 0.8 : 0.88);
    if (c.beard?.id) add(c.beard.id, c.beard.color ?? hair, c.beard.amount ?? 0.9);
    if (c.brows !== null) add('brow_' + (c.brows?.id ?? 'natural'), c.brows?.color ?? hair, c.brows?.amount ?? 0.92);
    const [detail, iris, ...masks] = await Promise.all([
      this.lib.image('detail'),
      this.lib.image('iris'),
      ...L.map((l) => l[0]),
    ]);
    if (ver !== this._ver || this._disposed) return;
    const x = this._canvas.getContext(),
      t = (this._tmp ??= Object.assign(document.createElement('canvas'), { width: n, height: n })),
      y = t.getContext('2d');
    x.globalCompositeOperation = 'source-over';
    x.globalAlpha = 1;
    x.fillStyle = c.skin;
    x.fillRect(0, 0, n, n);
    x.globalCompositeOperation = 'multiply';
    x.drawImage(detail, 0, 0, n, n);
    x.globalCompositeOperation = 'source-over';
    masks.forEach((m, i) => {
      y.globalCompositeOperation = 'copy';
      y.drawImage(m, 0, 0, n, n);
      y.globalCompositeOperation = 'source-in';
      y.fillStyle = L[i][1];
      y.fillRect(0, 0, n, n);
      x.globalAlpha = Math.min(1, L[i][2]);
      x.drawImage(t, 0, 0);
    });
    x.globalAlpha = 1;
    this._canvas.update(false);
    const e = this._eye.getContext();
    e.globalCompositeOperation = 'source-over';
    e.fillStyle = '#efe9e4';
    e.fillRect(0, 0, 256, 256);
    y.clearRect(0, 0, n, n);
    y.globalCompositeOperation = 'source-over';
    y.drawImage(iris, 0, 0, 256, 256);
    y.globalCompositeOperation = 'multiply';
    y.fillStyle = c.eyes ?? '#5a4632';
    y.fillRect(0, 0, 256, 256);
    y.globalCompositeOperation = 'destination-in';
    y.drawImage(iris, 0, 0, 256, 256);
    e.drawImage(t, 0, 0, 256, 256, 64, 64, 128, 128);
    e.globalAlpha = 0.85;
    e.fillStyle = '#fff';
    e.beginPath();
    e.arc(112, 112, 6, 0, 7);
    e.fill();
    e.globalAlpha = 1;
    this._eye.update(false);
  }
  _tick(dt) {
    super._tick(dt);
    if (!this._targets) return;
    this._sway(dt);
    if (this._ex) {
      const e = this._ex;
      e.t = Math.min(1, e.t + dt / e.d);
      const k = e.t * e.t * (3 - 2 * e.t);
      for (const n of this._active.info.expressions) this._setMorph(n, (e.from[n] ?? 0) * (1 - k) + (e.to[n] ?? 0) * k);
      if (e.t >= 1) this._ex = null;
    }
    this._blink -= dt;
    if (this._blink < 0.16 && !this._ex) {
      const b = this._blink < 0 ? 0 : Math.sin((Math.PI * (0.16 - this._blink)) / 0.16);
      for (const n of ['blinkLeft', 'blinkRight']) this._setMorph(n, Math.max(b, this.config.expression?.[n] ?? 0));
      if (this._blink < 0) this._blink = 2 + Math.random() * 4;
    }
  }
  dispose() {
    this._ver++;
    this.lib.scene.onAfterAnimationsObservable.remove(this._hangObs);
    for (const t of this._textures ?? []) t.dispose();
    for (const m of Object.values(this._mat ?? {})) m.dispose(false, false);
    this._canvas?.dispose();
    this._eye?.dispose();
    super.dispose();
  }
}
