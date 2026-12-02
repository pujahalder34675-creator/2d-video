"""Rhubarb Lip Sync v1.14.0 wrapper using `--recognizer phonetic -f json` with deterministic offline fallback."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np


def _fallback_phonetic_cues(wav_path: Path, text: str = "") -> Dict:
    """Deterministic acoustic-envelope + Devanagari phonetic viseme extractor when Rhubarb binary is absent."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    dur = nframes / float(sr)
    step_sec = 0.08
    step_n = max(1, int(sr * step_sec))
    n_bins = max(1, len(samples) // step_n)

    # Map Devanagari characters to approximate Rhubarb visemes for natural mouth shape diversity
    char_visemes: List[str] = []
    for ch in text:
        if ch in "पफबभम":
            char_visemes.append("A")
        elif ch in "आाऐैऔौ":
            char_visemes.append("D")
        elif ch in "ओोउऊुू":
            char_visemes.append("F")
        elif ch in "एेइईिी":
            char_visemes.append("C")
        elif ch in "अह":
            char_visemes.append("E")
        elif ch in "वफ":
            char_visemes.append("G")
        elif ch in "ल":
            char_visemes.append("H")
        elif ch.isalpha():
            char_visemes.append("B")
    if not char_visemes:
        char_visemes = ["B", "C", "D", "E", "F", "B", "C"]

    raw_cues: List[Dict[str, object]] = []
    for i in range(n_bins):
        seg = samples[i * step_n : (i + 1) * step_n]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        t0 = round(i * step_sec, 3)
        t1 = round(min(dur, (i + 1) * step_sec), 3)
        if rms < 0.025:
            val = "X"
        else:
            idx = int((i / max(1, n_bins)) * len(char_visemes)) % len(char_visemes)
            val = char_visemes[idx]
            if rms > 0.14 and val in ("B", "C"):
                val = "D"
        if raw_cues and raw_cues[-1]["value"] == val:
            raw_cues[-1]["end"] = t1
        else:
            raw_cues.append({"start": t0, "end": t1, "value": val})

    return {
        "metadata": {
            "soundFile": str(wav_path.name),
            "duration": round(dur, 3),
            "recognizer": "phonetic-fallback",
        },
        "mouthCues": raw_cues,
    }


def extract_mouth_cues(
    wav_path: Path,
    out_json: Path,
    text: str = "",
    rhubarb_bin: str = "rhubarb",
) -> Dict:
    """Run Rhubarb Lip Sync v1.14.0 (`--recognizer phonetic -f json`) on a character dialogue WAV."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    exe = shutil.which(rhubarb_bin)
    if exe:
        cmd = [
            exe,
            "--recognizer",
            "phonetic",
            "-f",
            "json",
            "-o",
            str(out_json),
            str(wav_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with out_json.open("r", encoding="utf-8") as f:
            return json.load(f)

    # Air-gapped fallback when rhubarb binary is not installed locally
    data = _fallback_phonetic_cues(wav_path, text=text)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data
