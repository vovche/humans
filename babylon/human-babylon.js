/**
 * Anatomical human for Babylon.js. Works with the UMD build (window.BABYLON) and with
 *   import * as BABYLON from '@babylonjs/core'; import '@babylonjs/loaders/glTF';
 *
 *   const lib   = new HumanLibrary(BABYLON, scene, './models/');
 *   const human = await lib.spawn('man_mid', { clip: 'idle' });
 *   human.setVelocity(new BABYLON.Vector3(0, 0, 1.3));      // walks, feet match the speed
 *   await human.setModel('man_muscles');                    // same pose, other layer
 *   const crowd = await lib.crowd(people);                  // thousands, animation baked to a texture
 */
const ONE_SHOT_BACK_TO = 'idle';

export class HumanLibrary {
  /** @param BABYLON namespace  @param scene  @param {string} baseUrl folder holding human_*.glb and human_*.json */
  constructor(BABYLON, scene, baseUrl = './models/') {
    this.B = BABYLON;
    this.scene = scene;
    this.baseUrl = baseUrl;
    this._cache = new Map();
  }
  /** Loads a preset once: <man|woman|girl|boy>, alone or with _mid, _low, _crowd, _muscles, _skeleton. */
  load(name) {
    if (!this._cache.has(name)) {
      const p = (async () => {
        const [container, info] = await Promise.all([
          this.B.LoadAssetContainerAsync(`${this.baseUrl}human_${name}.glb`, this.scene),
          fetch(`${this.baseUrl}human_${name}.json`).then((r) => {
            if (!r.ok) throw new Error(`human_${name}.json: ${r.status}`);
            return r.json();
          }),
        ]);
        return { container, info };
      })();
      p.catch(() => this._cache.delete(name));
      this._cache.set(name, p);
    }
    return this._cache.get(name);
  }
  /** Individually animated character. */
  async spawn(model = 'man_mid', { clip = 'idle', position, heading = 0, fade = 0.25 } = {}) {
    const h = new Human(this, fade);
    if (position) h.root.position.copyFrom(position);
    h.heading = heading;
    await h.setModel(model);
    h.play(clip, { fade: 0 });
    return h;
  }
  /** Instanced crowd. people: [{ position, heading?, clip?, speed?, phase?, scale? }] */
  async crowd(people, { model = 'man_crowd', fps = 30, clips } = {}) {
    const { container, info } = await this.load(model);
    return new Crowd(this, container, info, people, fps, clips);
  }
  dispose() {
    for (const p of this._cache.values())
      p.then(
        (m) => m.container.dispose(),
        () => {},
      );
    this._cache.clear();
  }
}

export class Human {
  constructor(lib, fade) {
    const B = lib.B;
    this.lib = lib;
    this.fade = fade;
    this.root = new B.TransformNode('human', lib.scene);
    this.clip = null;
    this.time = 0;
    this.speed = 1;
    this.loop = true;
    this.velocity = null;
    this.onEnd = null;
    this._variants = new Map();
    this._times = {};
    this._active = null;
    this._req = 0;
    this._lod = null;
    this._obs = lib.scene.onBeforeAnimationsObservable.add(() =>
      this._tick(Math.min(lib.scene.getEngine().getDeltaTime() / 1000, 0.1)),
    );
  }
  /** Rotation around Y in radians; 0 looks along +Z. */
  get heading() {
    return this.root.rotation.y;
  }
  set heading(v) {
    this.root.rotation.y = v;
  }
  get model() {
    return this._active?.name ?? null;
  }
  get meshes() {
    return this._active?.meshes ?? [];
  }
  get clips() {
    return Object.keys(this._active?.info.clips ?? {});
  }

  /** Swap layer or level of detail and keep clip and phase. */
  async setModel(name) {
    const req = ++this._req,
      v = await this._variant(name);
    if (req !== this._req || this._disposed) return;
    if (this._active === v) return;
    this._active?.holder.setEnabled(false);
    this._active = v;
    v.holder.setEnabled(true);
    v.weights.clear();
    if (this.clip) {
      v.weights.set(this.clip, 1);
    }
    this._apply();
  }
  async _variant(name) {
    if (this._variants.has(name)) return this._variants.get(name);
    const { container, info } = await this.lib.load(name);
    if (this._variants.has(name)) return this._variants.get(name);
    const B = this.lib.B,
      holder = new B.TransformNode(`human_${name}`, this.lib.scene);
    holder.parent = this.root;
    const inst = container.instantiateModelsToScene((n) => n, false, { doNotInstantiate: true });
    for (const n of inst.rootNodes) n.parent = holder;
    const meshes = holder.getChildMeshes(false).filter((m) => m.getTotalVertices() > 0);
    for (const m of meshes) m.alwaysSelectAsActiveMesh = true; // skinned bounds are those of the rest pose
    const groups = new Map(inst.animationGroups.map((g) => [g.name, g]));
    for (const g of groups.values()) {
      g.start(true);
      g.pause();
      g.setWeightForAllAnimatables(0);
    }
    holder.setEnabled(false);
    const v = { name, info, inst, holder, meshes, groups, weights: new Map() };
    this._variants.set(name, v);
    return v;
  }
  /** Cross-fade to a clip. Clips that do not loop return to idle, or call onEnd. */
  play(clip, { fade = this.fade, speed = 1, loop, restart = false, onEnd = null, then = null } = {}) {
    // then: clip that follows at the place where this one ends (get_up, car_exit, carjack_npc)
    const meta = this._active?.info.clips[clip];
    if (!meta) throw new Error(`Unknown clip "${clip}". Available: ${this.clips.join(', ')}`);
    this.speed = speed;
    this.loop = loop ?? meta.loop;
    this.onEnd = onEnd;
    this._rebase = then;
    if (this.clip === clip && !restart) return this;
    const prev = this._active.info.clips[this.clip],
      gait = (c) => c === 'walk' || c === 'run';
    // walk <-> run keeps the step phase, so the feet do not cross while blending
    this.time = prev && gait(clip) && gait(this.clip) ? ((this.time / prev.duration) % 1) * meta.duration : 0;
    this.clip = clip;
    this._fadeLeft = fade;
    this._fadeTotal = fade;
    this._from = new Map(this._active.weights);
    if (!fade) {
      this._active.weights.clear();
      this._active.weights.set(clip, 1);
    }
    this._apply();
    return this;
  }
  /** Move the root by a clip offset [x, y, yaw] given in the character's own frame (x = left, y = back). */
  applyOffset([x, y, yaw]) {
    const h = this.heading,
      c = Math.cos(h),
      s = Math.sin(h),
      k = this.root.scaling.x,
      fx = -x * k,
      fz = -y * k; // character left is -X when facing +Z
    this.root.position.x += c * fx + s * fz;
    this.root.position.z += -s * fx + c * fz;
    this.heading = h - yaw;
  }
  /** Locomotion: world velocity in m/s. Picks idle, walk or run, scales playback, turns and moves the body. null stops it. */
  setVelocity(v) {
    this.velocity = v ? v.clone() : null;
    if (!v && (this.clip === 'walk' || this.clip === 'run')) this.play('idle');
    return this;
  }
  /** levels: [{ distance: 0, model: 'desktop' }, { distance: 8, model: 'mobile' }]. null turns it off. */
  setLod(levels) {
    this._lod = levels ? [...levels].sort((a, b) => a.distance - b.distance) : null;
    return this;
  }

  _tick(dt) {
    const v = this._active;
    if (!v || !this.clip) return;
    if (this.velocity) {
      const s = Math.hypot(this.velocity.x, this.velocity.z),
        C = v.info.clips;
      const split = this.clip === 'run' ? 1.9 : 2.2; // hysteresis
      const want = s < 0.1 ? 'idle' : s < split ? 'walk' : 'run';
      if (want !== this.clip) this.play(want);
      this.speed = want === 'idle' ? 1 : s / C[want].root_speed_mps;
      if (s >= 0.1) {
        const t = Math.atan2(this.velocity.x, this.velocity.z),
          d = Math.atan2(Math.sin(t - this.heading), Math.cos(t - this.heading));
        this.heading += d * Math.min(1, dt * 8);
        this.root.position.x += this.velocity.x * dt;
        this.root.position.z += this.velocity.z * dt;
      }
    }
    const len = v.info.clips[this.clip].duration;
    this.time += dt * this.speed;
    if (this.loop) this.time = ((this.time % len) + len) % len;
    else if (this.time >= len) {
      this.time = len;
      const cb = this.onEnd;
      this.onEnd = null;
      const end = v.info.clips[this.clip].end;
      if (this._rebase && end) {
        this.applyOffset(end);
        this.play(this._rebase, { fade: 0 });
        if (cb) cb(this);
      } else if (cb) cb(this);
      else if (this.clip !== ONE_SHOT_BACK_TO) this.play(ONE_SHOT_BACK_TO);
    }
    if (this._fadeLeft > 0) {
      this._fadeLeft = Math.max(0, this._fadeLeft - dt);
      const k = 1 - this._fadeLeft / this._fadeTotal,
        w = v.weights,
        a = k * k * (3 - 2 * k);
      w.clear();
      for (const [c, x] of this._from) if (x * (1 - a) > 1e-3) w.set(c, x * (1 - a));
      w.set(this.clip, (w.get(this.clip) ?? 0) + a);
    }
    if (this._lod) {
      const cam = this.lib.scene.activeCamera;
      if (cam) {
        const d = this.lib.B.Vector3.Distance(cam.globalPosition, this.root.getAbsolutePosition());
        let m = this._lod[0].model;
        for (const l of this._lod) if (d >= l.distance * (l.model === this._lodModel ? 0.92 : 1)) m = l.model;
        if (m !== this._lodModel) {
          this._lodModel = m;
          this.setModel(m).catch((e) => {
            console.error(e);
            this._lodModel = null;
          });
        }
      }
    }
    this._apply();
  }
  _apply() {
    const v = this._active;
    if (!v || !this.clip) return;
    for (const [n, g] of v.groups) {
      const w = v.weights.get(n) ?? 0;
      g.setWeightForAllAnimatables(w); // before goToFrame, or the first frame blends with the rest pose
      if (w > 0) {
        // every blended clip must be evaluated each frame, a frozen one drops out of the weighted sum
        const t = n === this.clip ? (this._times[n] = this.time) : (this._times[n] ?? 0);
        g.goToFrame(g.from + (g.to - g.from) * Math.min(1, t / v.info.clips[n].duration), true);
      }
    }
  }
  dispose() {
    this._disposed = true;
    this.lib.scene.onBeforeAnimationsObservable.remove(this._obs);
    for (const v of this._variants.values()) v.inst.dispose();
    this.root.dispose();
  }
}

export class Crowd {
  constructor(lib, container, info, people, fps, clipNames) {
    const B = lib.B,
      scene = lib.scene;
    this.lib = lib;
    this.info = info;
    this.fps = fps;
    this.count = people.length;
    const inst = container.instantiateModelsToScene((n) => 'crowd_' + n, false, { doNotInstantiate: true });
    this._inst = inst;
    this.root = inst.rootNodes[0];
    this.meshes = this.root.getChildMeshes(false).filter((m) => m.getTotalVertices() > 0);
    const skel = inst.skeletons[0],
      groups = new Map(inst.animationGroups.map((g) => [g.name.replace(/^crowd_/, ''), g]));
    const names = clipNames ?? [...groups.keys()];
    this.ranges = {};
    // bake every bone matrix of every frame into a float texture; the GPU does the rest
    const rows = [];
    for (const g of groups.values()) g.stop();
    for (const n of names) {
      const g = groups.get(n);
      if (!g) throw new Error(`Unknown clip "${n}"`);
      const f = Math.max(1, Math.round(info.clips[n].duration * fps)),
        start = rows.length;
      g.start(true);
      g.pause();
      for (let i = 0; i < f; i++) {
        g.goToFrame(g.from + ((g.to - g.from) * i) / (info.clips[n].loop ? f : f - 1 || 1));
        this.root.computeWorldMatrix(true);
        this.root.getChildTransformNodes(false).forEach((t) => t.computeWorldMatrix(true));
        skel.prepare(true);
        rows.push(new Float32Array(skel.getTransformMatrices(this.meshes[0])));
      }
      g.stop();
      this.ranges[n] = { start, end: rows.length - 1, frames: f };
    }
    for (const g of [...inst.animationGroups]) g.dispose();
    inst.animationGroups.length = 0;
    const data = new Float32Array(rows.length * rows[0].length);
    rows.forEach((r, i) => data.set(r, i * r.length));
    const texture = new B.VertexAnimationBaker(scene, skel).textureFromBakedVertexData(data);
    this.manager = new B.BakedVertexAnimationManager(scene);
    this.manager.texture = texture;
    this.manager.setAnimationParameters(0, 0, 0, fps);
    this._matrix = new Float32Array(16 * this.count);
    this._anim = new Float32Array(4 * this.count);
    this.people = people.map((p) => ({ heading: 0, clip: names[0], speed: 1, phase: Math.random(), scale: 1, ...p }));
    this.root.position.setAll(0);
    this.people.forEach((_, i) => {
      this._writeMatrix(i);
      this._writeAnim(i);
    });
    for (const m of this.meshes) {
      m.bakedVertexAnimationManager = this.manager;
      m.alwaysSelectAsActiveMesh = true;
      m.doNotSyncBoundingInfo = true;
      m.thinInstanceSetBuffer('matrix', this._local(m), 16, false);
      m.thinInstanceSetBuffer('bakedVertexAnimationSettingsInstanced', this._anim, 4, false);
    }
    this._obs = scene.onBeforeRenderObservable.add(() => {
      this.manager.time += Math.min(scene.getEngine().getDeltaTime() / 1000, 0.1);
    });
  }
  _writeMatrix(i) {
    const B = this.lib.B,
      p = this.people[i];
    B.Matrix.Compose(
      new B.Vector3(p.scale, p.scale, p.scale),
      B.Quaternion.RotationYawPitchRoll(p.heading, 0, 0),
      p.position,
    ).copyToArray(this._matrix, i * 16);
  }
  /** thin-instance matrices are applied before the mesh's own world matrix, so convert: L = W * P * W^-1 */
  _local(mesh) {
    const B = this.lib.B,
      w = mesh.computeWorldMatrix(true).clone(),
      inv = B.Matrix.Invert(w),
      t = new B.Matrix(),
      out = (mesh.__m ??= new Float32Array(16 * this.count));
    for (let i = 0; i < this.count; i++) {
      B.Matrix.FromArrayToRef(this._matrix, i * 16, t);
      w.multiply(t)
        .multiply(inv)
        .copyToArray(out, i * 16);
    }
    return out;
  }
  _writeAnim(i) {
    const p = this.people[i],
      r = this.ranges[p.clip];
    if (!r) throw new Error(`Clip "${p.clip}" is not baked`);
    this._anim.set([r.start, r.end, Math.floor(p.phase * r.frames), this.fps * p.speed], i * 4);
  }
  /** Change one person: crowd.set(3, { position, heading, clip, speed }). Call commit() after a batch of changes. */
  set(i, change) {
    Object.assign(this.people[i], change);
    this._writeMatrix(i);
    if ('clip' in change || 'speed' in change || 'phase' in change) {
      this._writeAnim(i);
      this._animDirty = true;
    }
    this._dirty = true;
  }
  commit() {
    for (const m of this.meshes) {
      if (this._dirty) {
        this._local(m);
        m.thinInstanceBufferUpdated('matrix');
      }
      if (this._animDirty) m.thinInstanceBufferUpdated('bakedVertexAnimationSettingsInstanced');
    }
    this._dirty = this._animDirty = false;
  }
  dispose() {
    this.lib.scene.onBeforeRenderObservable.remove(this._obs);
    this.manager.dispose(true);
    this._inst.dispose();
  }
}
