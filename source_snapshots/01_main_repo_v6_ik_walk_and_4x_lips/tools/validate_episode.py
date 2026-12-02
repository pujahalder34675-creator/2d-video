#!/usr/bin/env python3
"""Validate episode.json schema, word count (>=2100), shot count (>=110), Devanagari numerals, assets, and duration (>=960s)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audio_pipeline.tts_engine import VOICE_PROFILES
from engine.schema import Episode, load_episode


def estimate_episode_duration(ep: Episode) -> float:
    total = 0.0
    for s in ep.shots:
        profile = VOICE_PROFILES.get(s.speaker, VOICE_PROFILES["narrator"])
        wps = float(profile["wps"])
        words = len(s.text.split())
        punct = s.text.count("।") * 0.25 + s.text.count(",") * 0.14 + s.text.count("?") * 0.28 + s.text.count("!") * 0.22
        speech = max(1.15, words / wps + punct) if s.text else 1.5
        total += s.pause_before + speech + s.pause_after
    return total


def validate_assets(ep: Episode, assets_root: Path) -> list[str]:
    errors: list[str] = []
    checked_sets = set()
    checked_chars = set()
    checked_props = set()
    checked_sfx = set()

    for s in ep.shots:
        if s.set_id not in checked_sets:
            checked_sets.add(s.set_id)
            if not (assets_root / "sets" / s.set_id / "bg.png").exists():
                errors.append(f"Missing set backdrop: assets/sets/{s.set_id}/bg.png")
        for c in s.characters:
            if c.char_id not in checked_chars:
                checked_chars.add(c.char_id)
                if not (assets_root / "rigs" / c.char_id / "rig.json").exists():
                    errors.append(f"Missing character rig: assets/rigs/{c.char_id}/rig.json")
        for p in s.props:
            if p.prop_id not in checked_props:
                checked_props.add(p.prop_id)
                if p.prop_id == "pickup_truck":
                    req = ("pickup_truck_body.png", "pickup_truck_wheel.png")
                elif p.prop_id == "bicycle":
                    req = ("bicycle_frame.png", "bicycle_wheel.png")
                else:
                    req = (f"{p.prop_id}.png",)
                for r in req:
                    if not (assets_root / "props" / r).exists():
                        errors.append(f"Missing prop sprite: assets/props/{r}")
        for trig in s.sfx:
            if trig.sfx_id not in checked_sfx:
                checked_sfx.add(trig.sfx_id)
                if not (assets_root / "sfx" / f"{trig.sfx_id}.wav").exists():
                    errors.append(f"Missing SFX WAV: assets/sfx/{trig.sfx_id}.wav")
        if s.ambience != "silence" and s.ambience not in checked_sfx:
            checked_sfx.add(s.ambience)
            if not (assets_root / "sfx" / f"{s.ambience}.wav").exists():
                errors.append(f"Missing ambience WAV: assets/sfx/{s.ambience}.wav")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Hindi horror episode script and assets.")
    parser.add_argument("episode", help="Path to episode.json")
    parser.add_argument("--assets-dir", default=str(REPO_ROOT / "assets"))
    parser.add_argument("--timeline", default=None, help="Optional synthesized timeline.json to verify exact duration")
    parser.add_argument("--mode", choices=["full", "smoke"], default="full")
    parser.add_argument("--min-words", type=int, default=2100)
    parser.add_argument("--min-shots", type=int, default=110)
    parser.add_argument("--min-duration", type=float, default=960.0)
    args = parser.parse_args()

    ep = load_episode(args.episode)
    words = ep.word_count()
    shots = len(ep.shots)
    raw_digits = ep.find_raw_digits()
    smoke_shots = [s for s in ep.shots if s.smoke_test]

    if args.timeline and Path(args.timeline).exists():
        with Path(args.timeline).open("r", encoding="utf-8") as f:
            tl = json.load(f)
        duration = float(tl["total_duration_sec"])
        dur_source = "synthesized timeline.json"
    else:
        duration = estimate_episode_duration(ep)
        dur_source = "estimated from Devanagari word rate + pauses"

    errors: list[str] = []
    if raw_digits:
        sample = "; ".join(f"{sid}: {txt[:40]}" for sid, txt in raw_digits[:5])
        errors.append(f"Found raw ASCII digits in {len(raw_digits)} spoken line(s): {sample}")
    if words < args.min_words:
        errors.append(f"Word count {words} is below minimum {args.min_words}")
    if shots < args.min_shots:
        errors.append(f"Shot count {shots} is below minimum {args.min_shots}")
    if not smoke_shots:
        errors.append("No shots marked with smoke_test=true")
    if args.mode == "full" and duration < args.min_duration:
        errors.append(f"Episode duration {duration:.1f}s ({dur_source}) is below minimum {args.min_duration:.1f}s")

    asset_errors = validate_assets(ep, Path(args.assets_dir))
    errors.extend(asset_errors)

    print(f"Episode:      {ep.episode_id} ({ep.title_en})")
    print(f"Shots:        {shots} (smoke subset: {len(smoke_shots)})")
    print(f"Words:        {words} Devanagari words")
    print(f"Raw Digits:   {len(raw_digits)}")
    print(f"Duration:     {duration:.1f}s ({duration / 60.0:.2f} min) [{dur_source}]")
    print(f"Asset Checks: {'PASS' if not asset_errors else f'{len(asset_errors)} missing'}")

    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("\nVALIDATION PASSED.")


if __name__ == "__main__":
    main()
