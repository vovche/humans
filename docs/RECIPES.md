# Recipes

Run `npm test` after each one.

## Add an outfit button

Add an entry to `PRESETS` in `demo/app.js` using ids from `catalog.json`, then add `preset.<name>` to `TEXT.en` and `TEXT.uk` in `demo/i18n.js`.

## Add a print or a pattern

Add one drawing function to `PRINTS` (512 × 512, transparent) or `PATTERNS` (512 × 512, must tile) in `babylon/prints.js`. Add `print.<id>` or `pattern.<id>` to both languages in `demo/i18n.js`, the id to `babylon/index.d.ts`, and run `npm run catalog`. No model has to be rebuilt.

## Add an accessory

Gloves, masks, headwear, neckwear, capes and bags are functions in `build/gear.py` that return a `Part`. Use `Body.lift` to lay things on a worn T-shirt, `Body.bind` for weights, `rigid(n, Bag=1.0)` for something that hangs from the hand. Then rebuild and label it as in steps 4 and 5 of [Add a garment](#add-a-garment).

## Add or change interface text

Edit both languages in `demo/i18n.js`. In code use `t('key')`; for ids of items, clips and sliders use `name(id)`.

## Add an interface language

1. Add a block with the same keys to `TEXT` and `NAMES`.
2. Extend `detectLang`, and the switch in `applyStatic` and `demo/app.js`: it toggles between two languages now.
3. Extend the message in the first script of `index.html`.
4. Add the new block to the test "the interface is complete in both languages".

## Change a default look

Edit `DEFAULTS` in `babylon/avatar-babylon.js`. Keep it a plain object literal: `simplify.py` reads it as text.

## Make a light model

```sh
pip install -r requirements.txt
python3 simplify.py woman --config schema/look-example.json --tris 3000 --rig humanoid --clips idle,walk,run -o models/human_eva.glb
```

`--config` takes `JSON.stringify(avatar.config)`. The result is one mesh with one material and baked clips:

```js
const h = await lib.spawn('eva', { clip: 'walk' });
const crowd = await lib.crowd(people, { model: 'boy_crowd' }); // one draw call for the whole crowd
```

Ready-made, in each character's default look:

| Suffix | Triangles | Clips |
| --- | --- | --- |
| `_mid` | about 6,000 | all |
| `_low` | 2,600 | 11 everyday ones and riding |
| `_crowd` | 1,700 | 11 everyday ones, for `lib.crowd` |

`sh tools/light_models.sh` rebuilds all twelve in a few minutes. Run it after a change to the default looks or the clips. A light model has vertex colours instead of textures, so prints and patterns are not carried over.

## Add a garment

Needs the model pipeline, see [PIPELINE.md](PIPELINE.md).

1. Everyday clothes, all characters: add an entry to `DEF` in `build/garments.py`. Swimwear and light tops, adults only: add an outline to `SHAPES` in `build/swim.py`, then entries in `DEF`, `SLOT` through its key, and `FOR`.
2. If it covers a body part completely, list that part in `hides` (`build/pack.py`) or `HIDES` (`build/swim.py`).
3. Swimwear must cover the cut-outs defined in `torso()`.
4. Rebuild the characters that wear it: `cd build && python3 pack.py woman`.
5. Run `npm run catalog`, add the label to `NAMES` in both languages, add the id to `babylon/index.d.ts`. For an adult-only item also add it to `ADULT_ONLY_ITEMS` in `tools/lib.mjs`.

## Add a clip

1. Motion capture: add it to the clip table in `build/clips.py`. Hand-made: add a function to `build/author.py`.
2. Run `python3 clips.py`, then `python3 pack.py`, in `build/`.
3. Run `npm run catalog`, add the label to `NAMES`, and put the id in a group in `GROUPS` in `demo/app.js`.
4. Light and anatomy models carry their own copy of the clips: run `sh tools/light_models.sh` and `python3 anatomy.py` if they need the new one.
