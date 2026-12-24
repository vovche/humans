# API

Types: [`babylon/index.d.ts`](../babylon/index.d.ts). Ids and ranges: [`catalog.json`](../catalog.json).

## AvatarLibrary

```js
const lib = new AvatarLibrary(BABYLON, scene, { models: './models/', textures: './textures/', textureSize: 1024 });
```

| Method | Result |
| --- | --- |
| `create(character, look?, { clip, position, heading, fade }?)` | A customisable `Avatar`. `look` is merged over the default look |
| `spawn(model, { clip, position, heading, fade }?)` | A fixed model, for example `'woman_low'` or `'man_skeleton'` |
| `crowd(people, { model, fps, clips }?)` | Instanced crowd; `people` is `[{ position, heading?, clip?, speed?, phase?, scale? }]` |
| `dispose()` | Frees loaded files |

A model is downloaded once and shared by every character made from it.

## Avatar

| Member | Meaning |
| --- | --- |
| `set(change)` | Merges a partial look; resolves when textures are ready. An unknown id throws an error that lists the valid ones |
| `config` | The current look. `JSON.stringify(avatar.config)` saves it |
| `options` | Items, sliders and expressions this character has |
| `setExpression({ smile: 0.8 }, seconds?)` | Blends to an expression; names left out return to 0 |
| `play(clip, { fade, speed, loop, restart, onEnd, then }?)` | Plays a clip; `then` names the clip that follows |
| `setVelocity(vector \| null)` | Walks or runs at that speed in m/s and turns to face the way; `null` stops |
| `heading` | Rotation in radians, 0 faces +Z |
| `root` | `TransformNode` to position the character |
| `clip`, `clips`, `meshes` | Current clip, all clips, all meshes |
| `dispose()` | Removes the character |

## Look

```js
{
  skin: '#e3b196', eyes: '#6b8f5e',
  hair: { id: 'bun', color: '#8c2f1c' },        // null: bald
  top: { id: 'croptop', color: '#f0b83c' },     // null: base top (man: bare chest)
  bottom: { id: 'shorts', color: '#2f4468' },   // null: base shorts, or nothing extra under a swimsuit
  back: { id: 'cape', color: '#c33a2a', print: 'hero67' }, bag: { id: 'shopper', print: { text: 'Milk, eggs' } },
  gloves: { id: 'fingerless' }, neck: { id: 'scarf' }, mask: null,
  outer: null, shoes: null, hat: null, glasses: { id: 'round' },
  face: { noseWidth: -0.4 },                    // -1..1; african, asian, age: 0..1
  body: { weight: 0.3 },                        // -1..1
  lips: { color: '#b4483f', amount: 0.75 },
}
```

### Prints and patterns

```js
eva.set({ top: { id: 'oversize', print: '67' } });                                         // a ready print
eva.set({ top: { print: { text: 'Six seven', color: '#ffffff', color2: '#c33a2a' } } });   // your own text
eva.set({ top: { print: null, printBack: 'capy', pattern: { id: 'stars', color: '#f0b83c' } } });
```

Which items take a print is listed under `printable` in [`catalog.json`](../catalog.json). Patterns work on `top`, `outer` and `bottom`. To add your own artwork while the page runs, put a drawing function in `PRINTS` or `PATTERNS` before you use its name.

## Car

```js
const car = await Car.load(BABYLON, scene, './models/');
car.seat(npc);                                    // npc: another adult avatar
const p = car.entryPoint(eva, 'carjack_player');  // { position, heading }: bring the player here first
await car.carjack(eva, npc);                      // the player drives, the driver gets up next to the car
car.speed = 8;                                    // m/s
car.steer = 0.2;                                  // wheel angle in radians
await car.exit();
```

`enter(avatar)` gets into an empty car. The car must stand still on level ground during these scenes.

## Ride

```js
const bike = await Ride.load(BABYLON, scene, 'bicycle', './models/');   // or 'motorcycle', 'scooter'
const p = bike.entryPoint(eva);     // { position, heading }: bring the character here first
await bike.mount(eva);
bike.speed = 5;                     // m/s; the pedals, wheels and riding clip follow
bike.steer = 0.2;                   // radians, positive turns right; bike and rider lean into the turn
await bike.dismount();              // stops, gets off, returns to idle beside it
```

`seat(avatar)` puts a rider on without the mounting clip. The vehicle scales itself to the rider (`fit` in `models/vehicles.json`). `allows(avatar)` is false for a child and the motorcycle.
