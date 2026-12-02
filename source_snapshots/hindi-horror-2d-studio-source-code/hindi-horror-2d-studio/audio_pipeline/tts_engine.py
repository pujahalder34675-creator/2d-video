"""Pluggable Hindi TTS engine: edge-tts (default CPU), gemini, elevenlabs, and offline deterministic test fallback."""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import urllib.request
import json
import wave
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

SAMPLE_RATE = 24000

VOICE_PROFILES: Dict[str, Dict[str, object]] = {
    "narrator": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Charon",
        "rate": "-10%",
        "pitch": "-8Hz",
        "wps": 3.15,
        "f0": 112.0,
    },
    "ram_bharose": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Fenrir",
        "rate": "+4%",
        "pitch": "+6Hz",
        "wps": 3.75,
        "f0": 148.0,
    },
    "raju": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Puck",
        "rate": "+0%",
        "pitch": "+12Hz",
        "wps": 3.55,
        "f0": 168.0,
    },
    "raghunath": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Algenib",
        "rate": "-8%",
        "pitch": "-14Hz",
        "wps": 3.10,
        "f0": 102.0,
    },
    "ghost_seth": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Orus",
        "rate": "-16%",
        "pitch": "-12Hz",
        "wps": 2.75,
        "f0": 92.0,
    },
    "ghost": {
        "edge_voice": "hi-IN-MadhurNeural",
        "gemini_voice": "Orus",
        "rate": "-16%",
        "pitch": "-12Hz",
        "wps": 2.75,
        "f0": 92.0,
    },
}


def write_mono_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 [-1, 1] mono audio to 16-bit PCM WAV without requiring soundfile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def read_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _convert_to_24k_mono_wav(src: Path, dst: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def _synthesize_offline(text: str, speaker: str, out_wav: Path) -> float:
    """Deterministic formant-modulated syllable cadence WAV for air-gapped CI/unit tests."""
    profile = VOICE_PROFILES.get(speaker, VOICE_PROFILES["narrator"])
    words = [w for w in text.split() if w.strip()]
    wps = float(profile["wps"])
    base_f0 = float(profile["f0"])

    # Natural duration proportional to Devanagari word count + punctuation pauses
    punct_pauses = text.count("।") * 0.25 + text.count(",") * 0.14 + text.count("?") * 0.28 + text.count("!") * 0.22
    dur = max(1.15, len(words) / wps + punct_pauses)
    n_samples = int(round(dur * SAMPLE_RATE))
    t = np.linspace(0.0, dur, n_samples, endpoint=False, dtype=np.float32)

    seed = int(hashlib.sha256(f"{speaker}:{text}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # Build syllable envelope matching word count so Rhubarb/visemes & sidechain ducking see realistic speech bursts
    env = np.zeros(n_samples, dtype=np.float32)
    n_syllables = max(3, int(len(words) * 2.1))
    syl_step = dur / n_syllables
    for i in range(n_syllables):
        s0 = int((i * syl_step + 0.02) * SAMPLE_RATE)
        s1 = int(((i + 0.78) * syl_step) * SAMPLE_RATE)
        if s1 > s0 and s1 <= n_samples:
            win = np.maximum(0.0, np.sin(np.linspace(0.0, np.pi, s1 - s0, dtype=np.float32))) ** 0.7
            amp = float(rng.uniform(0.55, 1.0))
            env[s0:s1] = np.maximum(env[s0:s1], win * amp)

    # Pitch contour with natural declination & subtle vibrato
    f0_t = base_f0 * (1.06 - 0.14 * (t / max(0.1, dur)) + 0.03 * np.sin(2.0 * np.pi * 2.6 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / SAMPLE_RATE

    # Rich harmonic buzz + formant shaping
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.10 * np.sin(5.0 * phase)
        + 0.05 * rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    )
    out = sig * env * 0.36
    write_mono_wav(out_wav, out, SAMPLE_RATE)
    return dur


async def _edge_tts_save(text: str, voice: str, rate: str, pitch: str, tmp_mp3: Path) -> None:
    import ssl
    import aiohttp  # type: ignore
    import edge_tts  # type: ignore

    ca_bundle = os.environ.get("SSL_CERT_FILE")
    if ca_bundle and Path(ca_bundle).exists():
        ssl_ctx = ssl.create_default_context(cafile=ca_bundle)
        connector = aiohttp.TCPConnector(ssl=ssl_ctx)
        try:
            comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, connector=connector)
            await comm.save(str(tmp_mp3))
        finally:
            await connector.close()
    else:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
        await comm.save(str(tmp_mp3))


def _synthesize_edge_tts(text: str, speaker: str, out_wav: Path) -> float:
    profile = VOICE_PROFILES.get(speaker, VOICE_PROFILES["narrator"])
    tmp_mp3 = out_wav.with_suffix(".mp3")
    asyncio.run(
        _edge_tts_save(
            text=text,
            voice=str(profile["edge_voice"]),
            rate=str(profile["rate"]),
            pitch=str(profile["pitch"]),
            tmp_mp3=tmp_mp3,
        )
    )
    _convert_to_24k_mono_wav(tmp_mp3, out_wav)
    tmp_mp3.unlink(missing_ok=True)
    return read_wav_duration(out_wav)


def _synthesize_elevenlabs(text: str, speaker: str, out_wav: Path) -> float:
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY env var is required for --tts-backend elevenlabs")
    voice_id = os.environ.get(f"ELEVENLABS_VOICE_{speaker.upper()}", os.environ.get("ELEVENLABS_VOICE_DEFAULT", "pNInz6obpgDQGcFmaJgB"))
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    payload = json.dumps({"text": text, "model_id": "eleven_multilingual_v2"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
        method="POST",
    )
    tmp_mp3 = out_wav.with_suffix(".mp3")
    with urllib.request.urlopen(req, timeout=45) as resp:
        tmp_mp3.write_bytes(resp.read())
    _convert_to_24k_mono_wav(tmp_mp3, out_wav)
    tmp_mp3.unlink(missing_ok=True)
    return read_wav_duration(out_wav)


def _synthesize_gemini(text: str, speaker: str, out_wav: Path) -> float:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY env var is required for --tts-backend gemini")
    raise NotImplementedError(
        "Configure your Gemini TTS endpoint/model in _synthesize_gemini() or use --tts-backend edge-tts (default CPU)."
    )


def synthesize_line(
    text: str,
    speaker: str,
    out_wav: Path,
    backend: str = "edge-tts",
) -> Tuple[Path, float]:
    """Synthesize a single spoken Hindi line to 24kHz mono WAV and return (path, duration_sec)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if not text.strip():
        # Silent beat shot
        dur = 1.5
        write_mono_wav(out_wav, np.zeros(int(dur * SAMPLE_RATE), dtype=np.float32), SAMPLE_RATE)
        return out_wav, dur

    if backend == "offline":
        dur = _synthesize_offline(text, speaker, out_wav)
    elif backend == "edge-tts":
        dur = _synthesize_edge_tts(text, speaker, out_wav)
    elif backend == "elevenlabs":
        dur = _synthesize_elevenlabs(text, speaker, out_wav)
    elif backend == "gemini":
        dur = _synthesize_gemini(text, speaker, out_wav)
    else:
        raise ValueError(f"Unknown TTS backend: {backend}")

    return out_wav, dur
