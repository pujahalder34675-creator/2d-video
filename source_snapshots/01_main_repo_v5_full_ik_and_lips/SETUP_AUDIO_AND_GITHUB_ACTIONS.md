# Hindi Horror 2D Studio — Complete Setup, Audio & GitHub Actions Guide

## 1. Videos & Deliverables Uploaded in This Drive Folder
- **Reference Exact Copies (Chandanpur Village Horror — Slots 1 to 5):**
  - `clip01_copy_final.mp4` (60s) — Driving blue hatchback, Shikha & Atul, forest pan, Chandanpur village sign, Baba warning, 3-shot ending.
  - `clip02_copy.mp4` (60s) — Baba walking away, locked hut door, Shikha & Atul dialogue, front car approach, wedding courtyard & dholak women, 4-shot Chacha/Chachi welcome.
  - `clip03_copy.mp4` (60s) — Courtyard conversation about Madhav, Chachi's warning, eerie night swamp.
  - `clip04_copy.mp4` (60s) — Chacha & Chachi indoor warning, 4-shot room, motorcycle key pickup.
  - `clip05_copy.mp4` (60s) — Night swamp with drifting mist, Atul & Shikha riding motorcycle with spinning spoked wheels, Banyan Sadhu meditating and opening eyes with warning.
- **Original Series (Kalighat Gaon — Parts 1 to 5 Extended):**
  - `ep02_kalighat_gaon.mp4` (82s) — Part 1: Red SUV driving, Meera & Vikram, Kalighat Gaon sign, Chaukidar Kaka warning.
  - `ep02_kalighat_part2_to_5.mp4` (119s) — Parts 2–5: Kaka walking smoothly into his open hut door & shutting it, living dholak/laddoo courtyard motion, Bua & Tauji warnings, Vikram & Meera motorcycle ride, Banyan Sadhu warning.
  - `ep02_kalighat_full_episode.mp4` (3m 21s) — Seamless stitched full Kalighat Gaon episode with v3 fixes (zero white halos, mustache-aligned mouths, smooth walk stride, animated hut door entry, living dholak background, storm rain & wind sway).
- **Source Code & QA Sheets:**
  - `hindi-horror-2d-studio.zip` — Complete reusable Python 3.11 + Pillow + NumPy + SciPy + Rhubarb + FFmpeg codebase, assets, episode JSON manifests, and GitHub Actions workflows.
  - `render-dvt-episode.yml` — Ready-to-use GitHub Actions workflow file (also bundled inside `.github/workflows/` in the zip).

---

## 2. Audio & Voice Setup (Locked 1-to-1 Character Voices)
Every character uses a **locked, consistent voice** across all shots so voices never swap mid-episode:

| Role | Kalighat Gaon Voice (Gemini TTS `hi-IN`) | Open-Source / Free `edge-tts` Equivalent (`hi-IN`) | Style / Tone |
| :--- | :--- | :--- | :--- |
| **Narrator** | `Charon` | `hi-IN-MadhurNeural` (`rate="-6%"`, `pitch="-6Hz"`) | Deep, calm, suspenseful horror storyteller |
| **Vikram** (Male Lead) | `Puck` | `hi-IN-MadhurNeural` (`rate="+4%"`, `pitch="+3Hz"`) | Confident, younger Indian male |
| **Meera** (Female Lead) | `Kore` | `hi-IN-SwaraNeural` (`rate="+2%"`, `pitch="+2Hz"`) | Clear, attentive young Indian woman |
| **Bua** (Aunt) | `Aoede` | `hi-IN-SwaraNeural` (`rate="-6%"`, `pitch="-4Hz"`) | Warm, worried older aunt |
| **Chaukidar Kaka / Tauji / Sadhu** | `Orus` | `hi-IN-MadhurNeural` (`rate="-10%"`, `pitch="-10Hz"`) | Grave, ominous, older warning voice |

### Audio Processing & Ambience Mix Pipeline
1. **Silence Trim & Loudness Normalization (FFmpeg):**
   ```bash
   ffmpeg -y -i raw_line.wav \
     -af "silenceremove=start_periods=1:start_silence=0.1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.1:start_threshold=-45dB,areverse,atempo=1.18,loudnorm=I=-16:TP=-1.5:LRA=9" \
     -ac 1 -ar 44100 clean_line.wav
   ```
2. **Phonetic Lip-Sync (Rhubarb Lip Sync v1.14.0):**
   Convert each speaking shot's padded WAV to 16 kHz mono and run:
   ```bash
   rhubarb --recognizer phonetic -f json -o assets/ep02_kalighat/rhubarb/shot_name.json shot_16k.wav
   ```
   `engine/dvt_pipeline.py` reads the generated JSON `mouthCues` (`A–H, X`) and renders natural curved teeth + mustache-over-mouth lip-sync automatically.
3. **Procedural Horror Soundscape Mix (NumPy / SciPy):**
   - Low eerie suspense drone (`55 Hz + 82.4 Hz + 110 Hz`, swelling from `0.055` to `0.095` during warning monologues).
   - Night cricket bed (`4250 Hz` pulse-gated chirps at `0.011` amplitude).
   - Vehicle engine rumble (`68 Hz + 102 Hz`) during driving shots.
   - Wooden door-close thud (`78 Hz` exponential decay + filtered impulse) synced to the exact closing frame of `hut_door_entry`.

---

## 3. How to Run Rendering on GitHub Actions
1. Unzip `hindi-horror-2d-studio.zip` and push it to a GitHub repository.
2. Make sure `.github/workflows/render-dvt-episode.yml` is in the default branch.
3. In GitHub, open the **Actions** tab -> click **Render 2D Hindi Horror Episode (CPU Pipeline)** -> click **Run workflow**.
4. Enter:
   - `episode_manifest`: e.g. `episodes/ep02_kalighat_gaon.json` or `episodes/ep02_kalighat_part2_to_5.json`
   - `assets_dir`: e.g. `assets/ep02_kalighat`
   - `output_name`: e.g. `my_new_episode.mp4`
5. Wait ~2–4 minutes (100% free GitHub Actions Ubuntu CPU runner — zero GPU required!), then download the finished MP4 from the **Artifacts** section of the workflow run.

---

## 4. Background & Character Motion Architecture
- **Built-In CPU Motion (`engine/living_bg.py` + `engine/dvt_pipeline.py`):**
  - `smooth_walk_warp`: Continuous SciPy `map_coordinates` 2-legged stride with zero pixel-shearing.
  - `render_hut_door_entry`: Real open doorway mask, character walking up steps & vanishing inside, and perspective-hinged wooden door swinging shut with flickering porch lantern.
  - `animate_dholak_courtyard`: Localized radial mesh-warp for drumming hands, 4 women rolling laddoos on independent phases, swaying marigold garlands, swinging lantern, and orbiting fireflies.
  - Storm rain streaks, lightning flashes, wind-swaying tree canopies, scrolling roads, spinning spoked wheels, and headlight cones.
- **Optional Open-Source GPU Upgrade (For Future Full-Scene AI Video Loops):**
  - **Wan 2.1 / Wan 2.2 I2V** (Apache 2.0) or **LTX-Video** (Apache 2.0) can turn any static painted background PNG into a 5-second animated MP4 loop on a local GPU (e.g. RTX 3060/4090 or Colab) which can then be composited behind our 2D lip-synced characters.
