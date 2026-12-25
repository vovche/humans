# Humans

**English** · [Українська](README.uk.md)

Customisable, animated 3D people for [Babylon.js](https://www.babylonjs.com/): a man, a woman, a girl and a boy, each with their own skeleton, wardrobe, face sliders and motion. No build step, no server code.

![The demo: character creator with a live 3D preview](docs/preview.jpg)

- **Looks:** 13 hairstyles, clothes, shoes, hats, glasses, gloves, masks, scarves, capes, backpacks and bags, 34–35 face sliders, makeup, any skin, hair or fabric colour. Beachwear, a Ukrainian-style pixel camouflage uniform and a police uniform for the adults.
- **Prints:** 67, NPC, 404, a sleepy capybara and more, or your own text, on shirts, capes, backpacks and shoppers. Seven patterns. All artwork is original.
- **Motion:** 74 clips for adults and 60 for children, computed for each skeleton: walking, running, crawling, gestures (the 6-7 one too), dances, swimming, fighting and car scenes (the last two for adults only).
- **Transport:** a motorcycle, a bicycle whose pedals follow the speed, and an electric scooter with its own stance; all three fit themselves to the rider. Plus a car with a carjacking scene. The car and the motorcycle are for adults.
- **Light versions:** ready low-poly models, a tool that makes your own, and crowds in one draw call.
- **Anatomy:** muscle and skeleton layers that play the same clips.

## Try it

| System | Command |
| --- | --- |
| Windows | double-click `start.bat` |
| Mac, Linux | `sh start.sh` |
| Node.js | `npm start` |

Opening `index.html` by double-click does not work: browsers do not let pages opened from disk load modules and models. The demo needs an internet connection for the Babylon.js library.

## Publish the demo on GitHub Pages

With the [GitHub CLI](https://cli.github.com/) signed in, `sh tools/publish.sh` does everything below in one go.

1. Push this folder to a GitHub repository, branch `main`.
2. Open **Settings → Pages**, set **Source** to **Deploy from a branch**, then choose `main` and `/ (root)`.
3. GitHub publishes the page after every push. Run `npm test` before you push.

Every path in the page is relative, so it works at `https://<user>.github.io/<repository>/` unchanged.

## Use it in your project

Copy `babylon/`, `models/` and `textures/` into your project.

```js
import * as BABYLON from '@babylonjs/core';
import '@babylonjs/loaders/glTF';
import { AvatarLibrary, Car } from './babylon/index.js';

const lib = new AvatarLibrary(BABYLON, scene, { models: '/models/', textures: '/textures/' });
const eva = await lib.create('woman', { hair: { id: 'bob', color: '#3a2417' }, top: { id: 'hoodie', color: '#c33a2a' } });

await eva.set({ skin: '#96603f', glasses: { id: 'aviator', lens: '#16181c' }, face: { noseWidth: -0.4 } });
eva.setExpression({ smile: 1 });
eva.play('dance_salsa');
eva.setVelocity(new BABYLON.Vector3(0, 0, 1.3)); // walks or runs, feet match the speed
```

More: [API](docs/API.md) · [recipes](docs/RECIPES.md) · [every item and clip id](catalog.json) · [how the models are made](docs/PIPELINE.md)

## Working with an AI assistant

The repository is laid out so that a coding agent can work in it without guessing: [AGENTS.md](AGENTS.md) holds the rules and the file map, [llms.txt](llms.txt) is a short index, [catalog.json](catalog.json) lists every valid id, [schema/look.schema.json](schema/look.schema.json) describes a character's look, and `npm test` checks the result in about a second.

## Limits

- A full character is 22–30 MB because it carries its whole wardrobe. Use `_mid`, `_low` or `_crowd` models, or make one with [`simplify.py`](docs/RECIPES.md#make-a-light-model).
- Clothes follow the skeleton without real-time cloth simulation, so fabric can clip slightly in extreme poses.
- The muscles and skeletons of the woman and the children are reconstructed from the scan of one adult man. They are not suitable for medical teaching.
- Tested with Babylon.js 9.38.1 and WebGL2.

## Licences

Everything made for this project (code, models, textures, animations, documents) is under [**CC BY-NC 4.0**](LICENSE): free to use and adapt with credit, **not for commercial use**. The `_muscles` and `_skeleton` files are the exception: they stay under **CC BY-SA 2.1 JP** and need attribution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
