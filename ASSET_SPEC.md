# Asset Specification (`ASSET_SPEC.md`)

`hindi-horror-2d-studio` is designed so you can drop in your own hand-painted Photoshop, Krita, Clip Studio Paint, or Procreate PNGs into `assets/` with **zero code modifications**.

## 1. Character Rigs (`assets/rigs/<char_id>/`)

Each character directory must contain transparent 32-bit RGBA PNGs plus `rig.json`:

| File | Recommended Canvas (px) | Default Pivot `(x, y)` | Notes |
| --- | --- | --- | --- |
| `torso.png` | `220 x 270` | `(110, 238)` | Hip center at bottom; facing **right** (`+X`). |
| `head.png` | `190 x 210` | `(95, 184)` | Neck base pivot; leave eye/mouth area blank for overlays. |
| `upper_arm_far.png` | `72 x 146` | `(36, 14)` | Drawn pointing straight **down** (`+Y`). |
| `forearm_far.png` | `68 x 138` | `(34, 14)` | Drawn pointing straight **down** (`+Y`). |
| `upper_arm_near.png` | `72 x 146` | `(36, 14)` | Drawn pointing straight **down** (`+Y`). |
| `forearm_near.png` | `68 x 138` | `(34, 14)` | Drawn pointing straight **down** (`+Y`). |
| `thigh_far.png` | `86 x 176` | `(43, 14)` | Drawn pointing straight **down** (`+Y`). |
| `shin_far.png` | `82 x 176` | `(41, 14)` | Drawn pointing straight **down** (`+Y`). |
| `thigh_near.png` | `86 x 176` | `(43, 14)` | Drawn pointing straight **down** (`+Y`). |
| `shin_near.png` | `82 x 176` | `(41, 14)` | Drawn pointing straight **down** (`+Y`). |

### Facial & Hand Overlays

- `eyes/`: `neutral.png`, `blink.png`, `angry.png`, `scared.png`, `shocked.png` (`84 x 42` RGBA, composited onto `head.png` at `face_offsets.eyes`).
- `mouths/`: Rhubarb standard visemes `A.png`, `B.png`, `C.png`, `D.png`, `E.png`, `F.png`, `G.png`, `H.png`, `X.png` (`64 x 38` RGBA, composited onto `head.png` at `face_offsets.mouth`).
- `hands/`: `open.png`, `point.png`, `grip_phone.png`, `hold_torch.png`, `fist.png` (`64 x 64` RGBA, wrist pivot at `(32, 12)`).

### `rig.json` Schema

- `base_scale`: Global scale multiplier for the character.
- `joints`: Offsets `[dx, dy]` relative to the character's ground/foot anchor `(0, 0)` (negative `dy` is upward).
- `lengths`: Bone lengths (`thigh`, `shin`, `upper_arm`, `forearm`) used by the 2-bone analytical IK solver.
- `pivots`: Pixel pivot `[px, py]` inside each PNG part.
- `face_offsets`: `[x, y]` top-left coordinates inside `head.png` for `eyes` and `mouth`.

## 2. Night Sets & 3-Layer Stage (`assets/sets/<set_id>/`)

All set layers are **`1920 x 1080`** PNGs:

1. `bg.png` (required): Full-bleed painted/cel-shaded night backdrop.
2. `mid_foliage.png` (optional, RGBA): Trees, vines, or bushes warped horizontally by the engine's sinusoidal wind-shear shader.
3. `fg_mask.png` (optional, RGBA): Foreground occlusion elements (Kirana wooden counter, rusty iron Haveli gate bars, doorframe, or roadside grass) composited **in front of** characters and props so legs/bodies never show hard rectangular cutoffs.

Included starter sets: `kirana_store_interior`, `kirana_store_exterior`, `raju_room`, `forest_road`, `kalakankar_muhana`, `haveli_veranda`.

## 3. Vehicles & Horror Props (`assets/props/`)

All prop files are transparent RGBA PNGs:

- `pickup_truck_body.png` (`640 x 290`) + `pickup_truck_wheel.png` (`104 x 104`, wheel centers at `(130, 222)` and `(508, 222)`)
- `bicycle_frame.png` (`410 x 240`) + `bicycle_wheel.png` (`116 x 116`, wheel centers at `(96, 176)` and `(318, 176)`)
- `red_landline.png` (`160 x 130`), `smartphone.png` (`90 x 150`), `flour_sack.png` (`180 x 210`), `ghee_tin.png` (`140 x 180`), `matchbox.png` (`110 x 78`), `fake_notes_bundle.png` (`340 x 200`), `red_envelope.png` (`240 x 160`)

## 4. Custom SFX & Ambience (`assets/sfx/`)

Drop your own mono or stereo WAV files into `assets/sfx/` using the exact names below to automatically override the procedural synthesizer:

- Ambience beds: `kirana_night.wav`, `forest_wind.wav`, `haveli_dread.wav`
- Spot Foley & stingers: `phone_ring.wav`, `bicycle_bell.wav`, `truck_drive.wav`, `gate_creak.wav`, `sack_thud.wav`, `paper_rustle.wav`, `stinger_boom.wav`, `footsteps_gravel.wav`, `door_knock.wav`
