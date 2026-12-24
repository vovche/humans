/**
 * Car with a driver door and three synchronised scenes: enter, exit, and pulling the driver out.
 *   const car = await Car.load(BABYLON, scene, './models/');
 *   car.seat(driver);                         // driver sits and holds the wheel
 *   await car.carjack(player, driver);        // player ends up driving, the former driver gets up beside the car
 */
export class Car {
  static async load(BABYLON, scene, baseUrl = './models/') {
    const [c, info] = await Promise.all([
      BABYLON.LoadAssetContainerAsync(baseUrl + 'car.glb', scene),
      fetch(baseUrl + 'car.json').then((r) => r.json()),
    ]);
    return new Car(BABYLON, scene, c, info);
  }
  constructor(B, scene, container, info) {
    this.B = B;
    this.scene = scene;
    this.info = info;
    this.root = new B.TransformNode('car_root', scene);
    this.driver = null;
    this.busy = false;
    this.speed = 0;
    this.steer = 0;
    const inst = container.instantiateModelsToScene((n) => n, true, { doNotInstantiate: true });
    this._inst = inst;
    for (const n of inst.rootNodes) n.parent = this.root;
    const all = this.root.getDescendants(false),
      f = (n) => all.find((o) => o.name === n);
    this.door = f('door_l');
    this.wheel = f('steering_wheel');
    this.wheels = ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'].map(f);
    this.meshes = this.root.getChildMeshes(false);
    this.setDoor(0);
    this._roll = 0;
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
    for (const m of this.meshes) if (m.material?.name.endsWith('car_paint')) m.material.albedoColor = c;
  }
  /** degrees */
  setDoor(deg) {
    this.doorAngle = deg;
    this.door.rotationQuaternion = this.B.Quaternion.RotationAxis(this.B.Axis.Y, (-deg * Math.PI) / 180);
  }
  _doorAt(name, t) {
    const k = this.info.door[name];
    let i = 0;
    while (i < k.length - 2 && t > k[i + 1][0]) i++;
    const [a, x] = k[i],
      [b, y] = k[i + 1],
      u = Math.min(1, Math.max(0, (t - a) / (b - a || 1))),
      s = u * u * (3 - 2 * u);
    return x + (y - x) * s;
  }
  /** Put a character into the car's frame. Clips with a car_ prefix, drive and carjack_ are authored in this frame. */
  attach(h) {
    h.setVelocity(null);
    h.root.parent = this.root;
    h.root.position.setAll(0);
    h.root.rotation.setAll(0);
    h._inCar = true;
  }
  detach(h) {
    h.root.computeWorldMatrix(true);
    const p = h.root.getAbsolutePosition().clone(),
      y = h.heading + this.heading;
    h.root.parent = null;
    h.root.position.copyFrom(p);
    h.root.position.y = this.root.position.y;
    h.heading = y;
    h._inCar = false;
  }
  seat(h) {
    this.attach(h);
    h.play('drive', { fade: 0 });
    this.driver = h;
  }
  /** World position and heading where a character must stand before entering. */
  entryPoint(h, clip = 'car_enter') {
    const [x, y, yaw] = h._active.info.clips[clip].start,
      v = this.B.Vector3.TransformCoordinates(new this.B.Vector3(-x, 0, -y), this.root.computeWorldMatrix(true));
    return { position: v, heading: this.heading - yaw };
  }
  _run(name, h, clip, next) {
    return new Promise((ok) => {
      this._scene = { name, h, clip };
      h.play(clip, {
        fade: 0,
        restart: true,
        onEnd: () => {
          this.setDoor(this._doorAt(name, 1e3));
          this._scene = null;
          next();
          ok();
        },
      });
    });
  }
  async enter(h) {
    if (this.busy || this.driver) return false;
    this.busy = true;
    this.attach(h);
    await this._run('car_enter', h, 'car_enter', () => {
      h.play('drive', { fade: 0.2 });
      this.driver = h;
    });
    this.busy = false;
    return true;
  }
  async exit() {
    const h = this.driver;
    if (this.busy || !h) return false;
    this.busy = true;
    this.driver = null;
    await this._run('car_exit', h, 'car_exit', () => {
      h.applyOffset(h._active.info.clips.car_exit.end);
      h.play('idle', { fade: 0 });
      this.detach(h);
    });
    this.busy = false;
    return true;
  }
  /** Resolves when the player is at the wheel. onNpcFree(driver) is called when the old driver stands again. */
  async carjack(player, driver = this.driver, { onNpcFree } = {}) {
    if (this.busy || !driver) return false;
    this.busy = true;
    this.attach(player);
    this.attach(driver);
    this.driver = null;
    driver.play('carjack_npc', {
      fade: 0,
      restart: true,
      onEnd: () => {
        driver.applyOffset(driver._active.info.clips.carjack_npc.end);
        driver.play('idle', { fade: 0 });
        this.detach(driver);
        onNpcFree?.(driver);
      },
    });
    await this._run('carjack', player, 'carjack_player', () => {
      player.play('drive', { fade: 0.2 });
      this.driver = player;
    });
    this.busy = false;
    return true;
  }
  _tick(dt) {
    const s = this._scene;
    if (s && s.h.clip === s.clip) this.setDoor(this._doorAt(s.name, s.h.time));
    if (this.driver?.clip === 'drive') {
      const d = this.driver,
        len = d._active.info.clips.drive.duration,
        t = (d.time / len) * 4;
      const k = [0, 10, 0, -9, 0],
        i = Math.min(3, Math.floor(t));
      this.wheel.rotationQuaternion = this.B.Quaternion.RotationAxis(
        (this._axis ??= (() => {
          const a = (this.info.geometry.wheel_tilt * Math.PI) / 180;
          return new this.B.Vector3(0, Math.sin(a), Math.cos(a));
        })()),
        0,
      );
    }
    if (this.speed) {
      const h = this.heading;
      this.heading += (this.steer * this.speed * dt) / 2.8;
      this.root.position.x += Math.sin(h) * this.speed * dt;
      this.root.position.z += Math.cos(h) * this.speed * dt;
      this._roll += (this.speed * dt) / 0.33;
    }
    this.wheels.forEach((w, i) => {
      const st = i < 2 ? this.B.Quaternion.RotationAxis(this.B.Axis.Y, -this.steer) : this.B.Quaternion.Identity();
      w.rotationQuaternion = st.multiply(this.B.Quaternion.RotationAxis(this.B.Axis.X, this._roll));
    });
  }
  dispose() {
    this.scene.onBeforeRenderObservable.remove(this._obs);
    this._inst.dispose();
    this.root.dispose();
  }
}
