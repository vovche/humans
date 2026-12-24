# Instructions for coding agents

Animated, customisable people for Babylon.js. Plain ES modules and static files: there is no bundler and nothing to install for the runtime or the demo.

## Commands

| Task | Command |
| --- | --- |
| Check everything (about 1 s, no dependencies, Node 20+) | `npm test` |
| Regenerate `catalog.json` and `schema/look.schema.json` | `npm run catalog` |
| Serve the demo | `NO_BROWSER=1 sh start.sh` (prints the URL) |
| Format JavaScript / Python | `npm run format` / `ruff format .` |
| Rebuild the ready-made light models | `sh tools/light_models.sh` |
| Push and publish the demo on GitHub Pages (only when the owner asks) | `sh tools/publish.sh` |
| Make a light model | `python3 simplify.py woman --config look.json --tris 3000 -o models/human_eva.glb` |

Run `npm test` before you finish. It does not open a browser: after a visual change, serve the demo and look at it.

## Where things are

| Path | What it is | Edit by hand? |
| --- | --- | --- |
| `index.html` | Demo page: markup, styles, offline message | yes |
| `demo/app.js` | Demo logic and controls | yes |
| `demo/i18n.js` | All interface text, English and Ukrainian | yes |
| `babylon/avatar-babylon.js` | `AvatarLibrary`, `Avatar`, default looks, layering of clothes | yes |
| `babylon/prints.js` | Prints and patterns, drawn on a canvas | yes |
| `babylon/human-babylon.js` | Playback, blending, walking, crowds | yes |
| `babylon/car-babylon.js` | `Car`: enter, exit, carjack | yes |
| `babylon/ride-babylon.js` | `Ride`: motorcycle, bicycle, scooter | yes |
| `babylon/index.d.ts` | Types; keep in step with the code | yes |
| `catalog.json`, `schema/look.schema.json` | Every valid id and range | no, `npm run catalog` |
| `models/`, `textures/` | Binary output of `build/` | no, see `docs/PIPELINE.md` |
| `build/` | Python that generates models and textures | yes |

Look up item, clip and slider ids in `catalog.json`. Do not guess them, and do not read the GLB files as text.

## Rules that must hold

1. **Adults only:** swimwear, light tops, bare torso, fight clips, car clips and the motorcycle clip exist only for `man` and `woman`. Never add them (or the uniforms: `combat_shirt`, `field_jacket`, `vest`, `cargo`, `combat_helmet`, `beret`) to `girl` or `boy`, and never add an option that undresses a child. The children keep their built-in base layer. A test enforces this.
2. **No nudity:** the body mesh has permanent cut-outs under the smallest swimsuit (`build/swim.py`, `torso`). Every new swimwear item must cover them. Do not fill them in.
3. **Two languages:** every visible string goes through `t()` or `name()` and exists in both `en` and `uk`. English is the default. Ukrainian is chosen when the browser lists Ukrainian or Russian.
4. **Relative paths:** the same files are served from a subfolder on GitHub Pages. Never start a path with `/`.
5. **Licences:** files ending in `_muscles` or `_skeleton` are CC BY-SA 2.1 JP. Keep their attribution on the page and in `THIRD_PARTY_NOTICES.md`.
6. **Original designs only:** no characters, costumes, emblems or logos from films, games, comics or anime. Genre is fine (a caped hero, spiky hair, a haori with a traditional wave pattern); a recognisable character is not.
7. **Uniforms:** the camouflage (`mm14` in `babylon/prints.js`) and the police look are our own drawings in the manner of real ones. Do not add official emblems, ranks, unit patches or badges of the Armed Forces of Ukraine or the National Police; plain text such as `ПОЛІЦІЯ` is fine.
8. **File size:** keep each file under 50 MB; GitHub rejects files over 100 MB.

## Things that surprise people

- 1 unit is 1 metre. `heading = 0` faces +Z.
- `Avatar.set()` merges into the current look. `null` takes an item off; a missing key leaves it alone.
- `top: null` shows a base top on the woman and children, and a bare chest on the man.
- Shadows: call `light._markMeshesAsLightDirty()` after filling the shadow map's `renderList`.
- Clothes are separate meshes. A garment's `hides` list in `models/human_*.json` names the body parts that disappear under it. `short: 1` means a garment leaves the waist bare, so trousers are not tucked in. `onepiece: 1` means it also replaces the bottom.
- The joint `LeftBag` is not in any clip. `Avatar._hang()` keeps it upright so that a shopper or handbag hangs down; `simplify.py` bakes the same.
- Morph targets that are not sliders: `underTop`, `underOuter`, `overOuter`, `underHat` settle layers; `flow` makes capes and scarves trail with speed.
- Prints sit on their own patches: nodes `print_<slot>` (front, or the only side) and `printback_<slot>`.
- Motorcycle and bicycle share saddle and grip positions (`build/ride.py`), so one `mount` / `dismount` pair serves both. Move those points and the clips and both meshes change together.
- `simplify.py` reads the default looks out of `avatar-babylon.js` as text, so keep `DEFAULTS` a plain literal.
- `simplify.py` repeats the layering rules of `Avatar.set()`. Change both together.

Step-by-step changes: `docs/RECIPES.md`. API: `docs/API.md`.
