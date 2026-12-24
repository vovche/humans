# How the models are made

The files in `models/` and `textures/` are finished. You need this only to change them.

## Set up

Python 3.11 or newer, about 1 GB of source data.

```sh
pip install -r requirements.txt -r build/requirements.txt
sh build/fetch_sources.sh        # MakeHuman and CMU motion capture into .src/
```

Intermediate files go to `.work/`. Both folders are ignored by git; override them with `SRC` and `WORK`.

## Run

```sh
cd build
python3 tex.py ../textures                 # face masks, fabric, skin
python3 clips.py                           # motion for the four skeletons
python3 pack.py                            # man, woman, girl, boy; or name some of them
python3 car.py ../models/car.glb
python3 ride.py                            # motorcycle, bicycle, scooter, vehicles.json
cd .. && npm run catalog && npm test
```

`pack.py` takes one to two minutes per character. It caches simulated cloth in `.work/sims.pkl`: delete that file after you change the cut or the looseness of a garment. The order matters: `pack.py` and `car.py` read what `clips.py` writes. Light models come from `simplify.py`.

## Scripts

| File | Job |
| --- | --- |
| `mh.py` | MakeHuman base mesh, targets, skin weights, four characters |
| `garments.py`, `swim.py`, `sim.py` | Clothes cut from the body helpers; swimwear and adult torso; cloth settling in Blender |
| `gear.py` | Gloves, masks, neckwear, capes, backpacks, bags, places for prints |
| `hair.py`, `acc.py` | Hair cards; shoes, hats, glasses |
| `tex.py` | Textures |
| `retarget.py`, `author.py`, `clips.py` | Motion capture transfer; hand-made gestures and car scenes; clip table |
| `ride.py` | Motorcycle, bicycle and scooter: contact points, clips, meshes |
| `car.py` | The car |
| `pack.py`, `glb.py` | Puts one character together; GLB writer |
| `dimorph.py`, `anatomy.py` | Muscles and skeletons |

Garment vertices are weighted sums of body vertices. That is why a garment drawn once fits every character, its weights and its body sliders.

## Not reproducible from this repository

The anatomy layers need two inputs that are not included: the rigged BodyParts3D meshes (`rigged.pkl`, about 110 MB) and their light versions. `anatomy.py` and `dimorph.py` show how the finished files were made, but will not run without them.

## How the woman's and children's anatomy was reconstructed

There is one source: the scan of an adult man. Its shape was changed in `dimorph.py`.

- **Woman:** the angle under the pubic bone goes from 53° to 76°; lower pelvis with a wider sacrum and outlet; smaller brow ridges, steeper forehead, narrower jaw and chin; narrower waist and lighter upper-body muscles.
- **Children:** large skull vault and small face, larger eye sockets, short nose, no second molars, growth plates in the long bones of the limbs, hands and feet, lighter muscles.

Missing: breast tissue, milk teeth, growth cartilage in the pelvis and spine.
