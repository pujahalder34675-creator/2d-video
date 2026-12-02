"""Procedural horror drone, ambience beds, and spot Foley synthesizer (auto-replaced if custom WAVs exist)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter

SAMPLE_RATE = 24000


def _save_wav(path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(samples)) + 1e-8)
    if peak > 0.95:
        samples = samples * (0.95 / peak)
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _bandpass(sig: np.ndarray, low: float, high: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    b, a = butter(3, [low / (sr / 2.0), min(0.98, high / (sr / 2.0))], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def _lowpass(sig: np.ndarray, cutoff: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    b, a = butter(3, min(0.98, cutoff / (sr / 2.0)), btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def _synth_kirana_night(dur: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(11)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    # Subtle fluorescent/tungsten 50Hz electrical hum + distant night crickets
    hum = 0.05 * np.sin(2 * np.pi * 50.0 * t) + 0.03 * np.sin(2 * np.pi * 100.0 * t)
    noise = _lowpass(rng.normal(0.0, 0.04, n).astype(np.float32), 260.0)
    # Crickets chirping at ~4.2 kHz pulsed
    cricket_pulse = (np.sin(2 * np.pi * 2.1 * t) > 0.35).astype(np.float32) * (0.5 + 0.5 * np.sin(2 * np.pi * 28.0 * t))
    crickets = 0.035 * np.sin(2 * np.pi * 4250.0 * t) * cricket_pulse
    return (hum + noise + crickets).astype(np.float32)


def _synth_forest_wind(dur: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(22)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    raw = rng.normal(0.0, 1.0, n).astype(np.float32)
    wind = _bandpass(raw, 160.0, 680.0) * (0.14 + 0.09 * np.sin(2 * np.pi * 0.25 * t))
    drone = 0.09 * np.sin(2 * np.pi * 55.0 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.17 * t))
    cricket = 0.025 * np.sin(2 * np.pi * 4400.0 * t) * (np.sin(2 * np.pi * 1.7 * t) > 0.5)
    return (wind + drone + cricket).astype(np.float32)


def _synth_haveli_dread(dur: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(33)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    # Dark detuned sub-bass horror drone (44 Hz + 45.5 Hz beating) + hollow eerie howl
    drone = 0.18 * np.sin(2 * np.pi * 44.0 * t) + 0.14 * np.sin(2 * np.pi * 45.4 * t) + 0.06 * np.sin(2 * np.pi * 88.0 * t)
    eerie = _bandpass(rng.normal(0.0, 0.35, n).astype(np.float32), 340.0, 520.0) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    return (drone + eerie).astype(np.float32)


def _synth_phone_ring(dur: float = 2.4) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    # Classic Indian rotary landline twin-bell ring
    burst = ((t % 1.2) < 0.75).astype(np.float32)
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 18.0 * t)
    bell = (np.sin(2 * np.pi * 1120.0 * t) + 0.7 * np.sin(2 * np.pi * 1480.0 * t)) * 0.35
    return (bell * mod * burst).astype(np.float32)


def _synth_bicycle_bell(dur: float = 1.2) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    env = np.exp(-t * 4.2) * (0.6 + 0.4 * np.sin(2 * np.pi * 24.0 * t))
    ring = (np.sin(2 * np.pi * 2420.0 * t) + 0.6 * np.sin(2 * np.pi * 3650.0 * t)) * 0.35
    return (ring * env).astype(np.float32)


def _synth_truck_drive(dur: float = 4.0) -> np.ndarray:
    rng = np.random.default_rng(44)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    engine = 0.22 * np.sin(2 * np.pi * 62.0 * t) + 0.14 * np.sin(2 * np.pi * 124.0 * t)
    chug = 0.75 + 0.25 * np.sin(2 * np.pi * 16.0 * t)
    gravel = _bandpass(rng.normal(0.0, 0.25, n).astype(np.float32), 200.0, 1400.0)
    env = np.minimum(1.0, t / 0.3) * np.minimum(1.0, (dur - t) / 0.4)
    return ((engine * chug + gravel) * env * 0.7).astype(np.float32)


def _synth_gate_creak(dur: float = 2.2) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    freq = 280.0 + 190.0 * np.sin(2 * np.pi * 0.65 * t) + 45.0 * np.sin(2 * np.pi * 9.0 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    creak = np.tanh(2.5 * np.sin(phase)) * 0.32
    env = np.sin(np.pi * t / dur) ** 0.6
    return (creak * env).astype(np.float32)


def _synth_sack_thud(dur: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(55)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    freq = 115.0 * np.exp(-t * 9.0) + 34.0
    thud = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * np.exp(-t * 8.5)
    grit = _lowpass(rng.normal(0.0, 0.35, n).astype(np.float32), 450.0) * np.exp(-t * 14.0)
    return ((thud * 0.65 + grit * 0.35)).astype(np.float32)


def _synth_paper_rustle(dur: float = 1.1) -> np.ndarray:
    rng = np.random.default_rng(66)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    noise = _bandpass(rng.normal(0.0, 0.6, n).astype(np.float32), 1800.0, 6200.0)
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 7.5 * t)) * np.sin(np.pi * t / dur)
    return (noise * env * 0.45).astype(np.float32)


def _synth_stinger_boom(dur: float = 2.6) -> np.ndarray:
    rng = np.random.default_rng(77)
    n = int(dur * SAMPLE_RATE)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    sub = np.sin(2 * np.pi * np.cumsum(72.0 * np.exp(-t * 1.4) + 30.0) / SAMPLE_RATE) * np.exp(-t * 1.35)
    metallic = (np.sin(2 * np.pi * 612.0 * t) + np.sin(2 * np.pi * 649.0 * t)) * np.exp(-t * 2.1) * 0.25
    impact = _lowpass(rng.normal(0.0, 0.5, n).astype(np.float32), 600.0) * np.exp(-t * 10.0)
    return np.tanh((sub * 0.85 + metallic + impact) * 1.2).astype(np.float32) * 0.75


def _synth_footsteps_gravel(dur: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(88)
    n = int(dur * SAMPLE_RATE)
    out = np.zeros(n, dtype=np.float32)
    for step_t in (0.15, 0.65, 1.15, 1.60):
        idx = int(step_t * SAMPLE_RATE)
        ln = int(0.18 * SAMPLE_RATE)
        if idx + ln < n:
            t_loc = np.linspace(0.0, 0.18, ln, dtype=np.float32)
            crunch = _bandpass(rng.normal(0.0, 0.45, ln).astype(np.float32), 500.0, 3200.0) * np.exp(-t_loc * 16.0)
            out[idx : idx + ln] += crunch
    return out


def _synth_door_knock(dur: float = 1.4) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    out = np.zeros(n, dtype=np.float32)
    for kt in (0.12, 0.44, 0.76):
        idx = int(kt * SAMPLE_RATE)
        ln = int(0.16 * SAMPLE_RATE)
        if idx + ln < n:
            t_loc = np.linspace(0.0, 0.16, ln, dtype=np.float32)
            knock = (np.sin(2 * np.pi * 175.0 * t_loc) + 0.5 * np.sin(2 * np.pi * 340.0 * t_loc)) * np.exp(-t_loc * 24.0)
            out[idx : idx + ln] += knock * 0.55
    return out


SYNTH_REGISTRY = {
    "kirana_night": _synth_kirana_night,
    "forest_wind": _synth_forest_wind,
    "haveli_dread": _synth_haveli_dread,
    "phone_ring": _synth_phone_ring,
    "bicycle_bell": _synth_bicycle_bell,
    "truck_drive": _synth_truck_drive,
    "gate_creak": _synth_gate_creak,
    "sack_thud": _synth_sack_thud,
    "paper_rustle": _synth_paper_rustle,
    "stinger_boom": _synth_stinger_boom,
    "footsteps_gravel": _synth_footsteps_gravel,
    "door_knock": _synth_door_knock,
}


def ensure_starter_sfx(sfx_dir: Path, force: bool = False) -> None:
    """Generate procedural WAVs for any missing SFX in `assets/sfx/` (preserving custom user WAVs)."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    for name, fn in SYNTH_REGISTRY.items():
        target = sfx_dir / f"{name}.wav"
        if force or not target.exists():
            _save_wav(target, fn(), SAMPLE_RATE)


if __name__ == "__main__":
    ensure_starter_sfx(Path(__file__).resolve().parent.parent / "assets" / "sfx")
