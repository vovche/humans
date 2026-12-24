/**
 * Motorcycle, bicycle and electric scooter that a character can get on, ride and get off.
 *   const bike = await Ride.load(BABYLON, scene, 'bicycle', './models/');
 *   const p = bike.entryPoint(eva);            // bring the character here first: { position, heading }
 *   await bike.mount(eva);
 *   bike.speed = 5; bike.steer = 0.2;          // m/s, radians; the pedals follow the speed
 *   await bike.dismount();
 */
const KINDS = {
  bicycle: { ride: 'bike_ride', wait: 'ride_wait', on: 'mount', off: 'dismount', lean: 0.32 },
  motorcycle: { ride: 'moto_ride', wait: 'ride_wait', on: 'mount', off: 'dismount', lean: 0.5 },
  scooter: { ride: 'scooter_ride', wait: 'scooter_ride', on: 'scooter_start', off: 'scooter_stop', lean: 0.2 },
};

export class Ride {
  static async load(BABYLON, scene, kind = 'bicycle', baseUrl = './models/') {
    if (!KINDS[kind]) throw new Error(`Unknown vehicle "${kind}". Available: ${Object.keys(KINDS).join(', ')}`);
    const [c, info] = await Promise.all([
      BABYLON.LoadAssetContainerAsync(`${baseUrl}${kind}.glb`, scene),
      fetch(`${baseUrl}vehicles.json`).then((r) => {
        if (!r.ok) throw new Error(`vehicles.json: ${r.status}`);
        return r.json();
      }),
    ]);
    return new Ride(BABYLON, scene, c, info, kind);
  }
  constructor(B, scene, container, info, kind) {
    this.B = B;
    this.scene = scene;
    this.info = info;
    this.kind = kind;
    this.rider = null;
    this.busy = false;
    this.speed = 0;
    this.steer = 0;
    this.root = new B.TransformNode(kind + '_root', scene);
    this.tilt = new B.TransformNode(kind + '_tilt', scene); // leans into turns together with the rider
    this.tilt.parent = this.root;
    this.frame = new B.TransformNode(kind + '_frame', scene); // sized to the rider
    this.frame.parent = this.tilt;
    this._inst = container.instantiateModelsToScene((n) => n, true, { doNotInstantiate: true });
    for (const n of this._inst.rootNodes) n.parent = this.frame;
    const all = this.frame.getDescendants(false),
      f = (n) => all.find((o) => o.name === n);
    this._part = Object.fromEntries(
      ['steer', 'wheel_f', 'wheel_r', 'crank', 'pedal_l', 'pedal_r'].map((n) => [n, f(n)]),
    );
    this.meshes = this.frame.getChildMeshes(false);
    this._roll = 0;
    this._turn = 0;
    this._lean = 0;
    this._obs = scene.onBeforeRenderObservable.add(() =>
      this._tick(Math.min(scene.getEngine().getDeltaTime() / 1000, 0.1)),
    );
  }
  get heading() {
    return this.root.rotation.y;
  }
  set heading(v) {
    this.root.rotation.y = v;
  }
  set color(hex) {
    const c = this.B.Color3.FromHexString(hex).toLinearSpace();
    for (const m of this.meshes) if (m.material?.name.endsWith('_paint')) m.material.albedoColor = c;
  }
  /** Can this character ride it? Children ride the bicycle and the scooter, not the motorcycle. */
  allows(h) {
    return h.clips.includes(KINDS[this.kind].ride);
  }
  _check(h) {
    if (!this.allows(h)) throw new Error(`This character has no "${KINDS[this.kind].ride}" clip`);
  }
  /** Size the vehicle for a character. Done by mount(), seat() and entryPoint(). */
  fit(h) {
    this.size = (this.info.fit[h.character ?? h._active.info.character] ?? 1) * h.root.scaling.x;
    this.frame.scaling.setAll(this.size);
  }
  _attach(h) {
    this.fit(h);
    h.setVelocity(null);
    h.root.parent = this.tilt;
    h.root.position.setAll(0);
    h.root.rotation.setAll(0);
  }
  _detach(h) {
    h.root.computeWorldMatrix(true);
    const p = h.root.getAbsolutePosition().clone(),
      y = h.heading + this.heading;
    h.root.parent = null;
    h.root.position.set(p.x, this.root.position.y, p.z);
    h.heading = y;
  }
  /** World position and heading where a character must stand to get on. */
  entryPoint(h) {
    this._check(h);
    this.fit(h);
    const [x, y, yaw] = h._active.info.clips[KINDS[this.kind].on].start,
      k = h.root.scaling.x;
    return {
      position: this.B.Vector3.TransformCoordinates(
        new this.B.Vector3(-x * k, 0, -y * k),
        this.root.computeWorldMatrix(true),
      ),
      heading: this.heading - yaw,
    };
  }
  /** Put a character on it at once. */
  seat(h) {
    this._check(h);
    this._attach(h);
    h.play(KINDS[this.kind].wait, { fade: 0 });
    this.rider = h;
  }
  async mount(h) {
    this._check(h);
    if (this.busy || this.rider) return false;
    this.busy = true;
    this.speed = this.steer = 0;
    this._attach(h);
    await new Promise((ok) => h.play(KINDS[this.kind].on, { fade: 0, restart: true, onEnd: ok }));
    h.play(KINDS[this.kind].wait, { fade: 0.15 });
    this.rider = h;
    this.busy = false;
    return true;
  }
  /** Stops and gets off. */
  async dismount() {
    const h = this.rider,
      K = KINDS[this.kind];
    if (this.busy || !h) return false;
    this.busy = true;
    this.speed = this.steer = 0;
    this.rider = null;
    h.speed = 1;
    if (h.clip !== K.wait) h.play(K.wait, { fade: 0.25 });
    await new Promise((ok) => setTimeout(ok, 320));
    await new Promise((ok) =>
      h.play(K.off, {
        fade: 0,
        restart: true,
        onEnd: () => {
          h.applyOffset(h._active.info.clips[K.off].end);
          h.play('idle', { fade: 0 });
          this._detach(h);
          ok();
        },
      }),
    );
    this.busy = false;
    return true;
  }
  _tick(dt) {
    const B = this.B,
      Q = B.Quaternion,
      K = KINDS[this.kind],
      k = this.size ?? 1,
      h = this.rider,
      ease = Math.min(1, dt * 7);
    this._turn += (this.steer - this._turn) * ease;
    if (this.speed) {
      const a = this.heading;
      this.heading += (Math.tan(this._turn) * this.speed * dt) / (this.info.wheelbase[this.kind] * k);
      this.root.position.x += Math.sin(a) * this.speed * dt;
      this.root.position.z += Math.cos(a) * this.speed * dt;
      this._roll += (this.speed * dt) / (this.info.wheel_radius[this.kind] * k);
    }
    // lean angle that balances the turn, within what the vehicle can do
    const g = (Math.tan(this._turn) * this.speed * Math.abs(this.speed)) / (this.info.wheelbase[this.kind] * k) / 9.81,
      want = Math.max(-K.lean, Math.min(K.lean, Math.atan(g)));
    this._lean += (want - this._lean) * ease;
    this.tilt.rotation.z = -this._lean;
    if (h && !this.busy) {
      const moving = Math.abs(this.speed) > 0.15,
        clip = moving ? K.ride : K.wait;
      if (h.clip !== clip) h.play(clip, { fade: 0.3 });
      h.speed = clip === 'bike_ride' ? this.speed / (this.info.metres_per_crank_turn * k) : 1;
    }
    const P = this._part,
      roll = Q.RotationAxis(B.Axis.X, this._roll);
    P.steer.rotationQuaternion = Q.RotationAxis(B.Axis.Y, -this._turn);
    P.wheel_f.rotationQuaternion = roll;
    P.wheel_r.rotationQuaternion = roll;
    if (P.crank) {
      const c =
        h?.clip === 'bike_ride'
          ? (h.time / h._active.info.clips.bike_ride.duration) * 2 * Math.PI
          : (this._crank ?? 1.6);
      this._crank = c;
      P.crank.rotationQuaternion = Q.RotationAxis(B.Axis.X, c);
      P.pedal_l.rotationQuaternion = P.pedal_r.rotationQuaternion = Q.RotationAxis(B.Axis.X, -c);
    }
  }
  dispose() {
    this.scene.onBeforeRenderObservable.remove(this._obs);
    this._inst.dispose();
    this.root.dispose();
  }
}
