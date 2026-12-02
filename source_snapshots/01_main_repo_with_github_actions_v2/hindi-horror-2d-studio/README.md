# hindi-horror-2d-studio

A standalone, MIT-licensed, 100% deterministic CPU pipeline that renders full **16+ minute (960–1,050s) 1920x1080 24 FPS 2D Hindi horror cartoon episodes** using Python 3.11, Pillow, NumPy, SciPy, Rhubarb Lip Sync v1.14.0 (`--recognizer phonetic`), and FFmpeg.

Zero AI video generation models. Zero GPU/CUDA dependencies. Zero paid SaaS lock-in.

## Highlights

- **2-Bone Analytical 2D IK Rig Engine (`engine/rig_engine.py`, `engine/ik_solver.py`)**: Multi-character layered PNG puppets with active-speaker Rhubarb lip-sync, natural blinking, breathing bob, walk cycles, reaction nods, and grounded contact shadows.
- **3-Layer Depth & Foreground Occlusion (`engine/stage_compositor.py`)**: `bg.png` -> swaying `mid_foliage.png` -> depth-sorted characters & vehicles -> `fg_mask.png` (Kirana counter, Haveli iron gate bars, cab frames).
- **Vectorized Night Horror FX (`engine/lighting_fx.py`, `engine/camera.py`)**: Deep indigo night multiply grade, flickering tungsten bulbs, twin-cone pickup truck headlights, sweeping flashlight beams, 2-layer scrolling fog, deterministic film grain, vignette, Ken Burns drift, and damped jump-scare camera shake.
- **Audio-First Multi-Speaker Hindi Pipeline (`audio_pipeline/`)**: Pluggable Hindi TTS (`edge-tts` default CPU, optional `gemini` / `elevenlabs` hooks, `--tts-backend offline` for air-gapped CI), Rhubarb v1.14.0 phonetic visemes, procedural horror SFX/ambience, telephone bandpass / ghost reverb, sidechain ducking, and `-14 LUFS` mastering.
- **Flagship 16+ Minute Episode (`episodes/ep01_aadhi_raat_ka_sauda/episode.json`)**: Complete 5-act Hindi horror story (*आधी रात का सौदा*), 2,200+ Devanagari words with zero raw ASCII digits, 110+ cinematic shots, and a 45-second `--mode smoke` subset.

## Quick Start (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate starter cel-shaded 2D rigs, 6 night sets, props, and SFX
python3 assets_builder/generate_starter_assets.py

# 2. Validate flagship 16+ minute episode schema, word count, and Devanagari numeral normalization
python3 tools/validate_episode.py episodes/ep01_aadhi_raat_ka_sauda/episode.json

# 3. Run the 45-second smoke-test pipeline (use --tts-backend edge-tts when online, or offline for air-gapped tests)
python3 -m audio_pipeline.audio_mixer \
  --episode episodes/ep01_aadhi_raat_ka_sauda/episode.json \
  --mode smoke \
  --tts-backend edge-tts \
  --build-dir build/ep01_smoke

# 4. Generate 4x4 visual QA contact sheet
python3 tools/qa_contact_sheet.py \
  --episode episodes/ep01_aadhi_raat_ka_sauda/episode.json \
  --timeline build/ep01_smoke/timeline.json \
  --out build/ep01_smoke/qa_contact_sheet.png

# 5. Render in parallel chunks & stitch final 1920x1080 24 FPS MP4 + SRT
python3 tools/render_chunk.py --episode episodes/ep01_aadhi_raat_ka_sauda/episode.json --build-dir build/ep01_smoke --chunk 0 --total-chunks 2 --workers 2
python3 tools/render_chunk.py --episode episodes/ep01_aadhi_raat_ka_sauda/episode.json --build-dir build/ep01_smoke --chunk 1 --total-chunks 2 --workers 2
python3 tools/stitch_episode.py --episode episodes/ep01_aadhi_raat_ka_sauda/episode.json --build-dir build/ep01_smoke --total-chunks 2
```

## GitHub Actions Cloud Rendering (16+ Minutes on Free CPU Runners)

- **PR / Push Smoke Check (`.github/workflows/ci-smoke-preview.yml`)**: Validates `episode.json`, runs a 45-second smoke render + QA contact sheet + `ffprobe` checks.
- **Full Episode Render (`.github/workflows/render-full-episode.yml`)**: Manual `workflow_dispatch` with 3 jobs:
  1. `prepare_audio_and_timeline`: Generates assets, downloads Rhubarb v1.14.0, synthesizes Hindi voices, extracts phonetic mouth cues, masters `-14 LUFS` 3-layer audio, validates `>=960s` duration, and builds `qa_contact_sheet.png`.
  2. `render_chunks`: 8-way parallel matrix (`chunk: 0..7`, 4 workers per runner) rendering at 12 FPS on twos -> 24 FPS H.264.
  3. `stitch_and_publish`: Lossless FFmpeg concat, AAC 192k muxing, `ffprobe` validation, and artifact upload (`.mp4`, `.srt`, `qa_contact_sheet.png`).

## Swapping Custom Art & Audio

See [`ASSET_SPEC.md`](ASSET_SPEC.md) for exact PNG dimensions, pivot coordinates, `fg_mask.png` occlusion rules, and custom WAV override paths in `assets/sfx/`.

## License

MIT License — see [`LICENSE`](LICENSE).
