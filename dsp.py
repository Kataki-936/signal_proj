"""Waveforge DSP core: pure numpy/scipy, no UI code.

All audio is float32 with shape (samples, channels), range -1..1.
"""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from fractions import Fraction

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from scipy import fft as sfft
from scipy import ndimage, signal


# --------------------------------------------------------------------------- helpers
def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")


def from_int16(p: np.ndarray) -> np.ndarray:
    return (p.astype(np.float32) / 32768.0)


def limit(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return x * (ceiling / m) if m > 1.0 else x


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    f = Fraction(sr_to, sr_from).limit_denominator(1000)
    return signal.resample_poly(x, f.numerator, f.denominator, axis=0).astype(np.float32)


# --------------------------------------------------------------------------- manipulation
def reverse(x: np.ndarray) -> np.ndarray:
    return x[::-1].copy()


def _phase_vocoder(y: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    kw = dict(nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, Z = signal.stft(y, boundary="zeros", padded=True, **kw)
    steps = np.arange(0, Z.shape[1] - 1, rate)
    omega = 2 * np.pi * hop * np.arange(Z.shape[0]) / n_fft
    acc = np.angle(Z[:, 0])
    out = np.empty((Z.shape[0], len(steps)), dtype=np.complex64)
    for i, s in enumerate(steps):
        k = int(s)
        frac = s - k
        a, b = Z[:, k], Z[:, k + 1]
        mag = (1 - frac) * np.abs(a) + frac * np.abs(b)
        out[:, i] = mag * np.exp(1j * acc)
        d = np.angle(b) - np.angle(a) - omega
        d -= 2 * np.pi * np.round(d / (2 * np.pi))
        acc += omega + d
    _, out_y = signal.istft(out, boundary=True, **kw)
    return out_y


def time_stretch(x: np.ndarray, rate: float) -> np.ndarray:
    """rate > 1 = faster/shorter, pitch preserved."""
    chans = [_phase_vocoder(x[:, c], rate) for c in range(x.shape[1])]
    n = min(len(c) for c in chans)
    return limit(np.stack([c[:n] for c in chans], axis=1))


def change_speed(x: np.ndarray, factor: float, keep_pitch: bool = False) -> np.ndarray:
    if abs(factor - 1) < 1e-6:
        return x
    if keep_pitch:
        return time_stretch(x, factor)
    f = Fraction(1 / factor).limit_denominator(64)
    return limit(signal.resample_poly(x, f.numerator, f.denominator, axis=0))


def pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-6:
        return x
    r = 2 ** (semitones / 12)
    return change_speed(time_stretch(x, 1 / r), r, keep_pitch=False)


# --------------------------------------------------------------------------- voice effects
def ring_mod(x, sr, freq, mix=1.0):
    t = np.arange(len(x)) / sr
    return (1 - mix) * x + mix * x * np.sin(2 * np.pi * freq * t)[:, None]


def vibrato(x, sr, rate=6.0, depth_ms=3.0):
    n = np.arange(len(x))
    pos = np.clip(n + depth_ms * 1e-3 * sr * np.sin(2 * np.pi * rate * n / sr), 0, len(x) - 1)
    return np.stack([np.interp(pos, n, x[:, c]) for c in range(x.shape[1])], axis=1)


def echo(x, sr, delay=0.22, feedback=0.45, taps=5):
    d = max(1, int(delay * sr))
    out = np.zeros((len(x) + d * taps, x.shape[1]), np.float32)
    out[: len(x)] += x
    for k in range(1, taps + 1):
        out[d * k : d * k + len(x)] += x * feedback**k
    return out


def _telephone(x, sr, _):
    sos = signal.butter(4, [300, min(3400, sr / 2 * 0.95)], "band", fs=sr, output="sos")
    return np.tanh(2.0 * signal.sosfilt(sos, x, axis=0))


def _robot(x, sr, _):
    return echo(ring_mod(x, sr, 55, 1.0), sr, 0.008, 0.6, 3)


def _alien(x, sr, _):
    return ring_mod(vibrato(pitch_shift(x, 4), sr, 9.0, 2.5), sr, 300, 0.35)


PRESETS = {
    "Custom Pitch": ("Use the slider", lambda x, sr, st: pitch_shift(x, st)),
    "Chipmunk": ("High and squeaky", lambda x, sr, st: pitch_shift(x, 7)),
    "Deep Voice": ("Low and heavy", lambda x, sr, st: pitch_shift(x, -5)),
    "Giant": ("Huge rumble", lambda x, sr, st: echo(pitch_shift(x, -9), sr, 0.06, 0.3, 2)),
    "Robot": ("Metallic ring-mod", _robot),
    "Alien": ("Warbling visitor", _alien),
    "Telephone": ("Band-limited lo-fi", _telephone),
    "Cave Echo": ("Big hollow space", lambda x, sr, st: echo(x, sr, 0.18, 0.55, 6)),
}


def voice(x, sr, preset, semitones=0.0):
    return limit(PRESETS[preset][1](x, sr, semitones))


# --------------------------------------------------------------------------- encryption: audio -> muffled
# No password: everything needed to reverse it is stored in a small header, so any copy of Waveforge can decrypt.
# This is scrambling, not secret-keeping. Layers (all exactly reversible):
#   1. shuffle 2048-sample blocks (seed stored in the header)  -> destroys timing
#   2. heavy low-pass with a -48 dB floor (never zero)         -> "muffled", inverted by dividing the spectrum back
#   3. drop the level                                          -> quiet
# Stored as 32-bit float so the quiet high frequencies survive and can be boosted back.
MAGIC = b"WFM3"
HEADER_LEN = 32           # header lives in the first 32 samples, one byte per sample
BLOCK = 2048
FLOOR = 10 ** (-48 / 20)
MUFFLE = {"Heavy (300 Hz)": 300, "Medium (700 Hz)": 700, "Light (1500 Hz)": 1500}
VOLUME = {"Quiet (-18 dB)": 3, "Very quiet (-30 dB)": 5, "Normal (0 dB)": 0}


def _keystream(key: bytes, nonce: bytes, n: int) -> np.ndarray:
    enc = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor()
    return np.frombuffer(enc.update(bytes(n)), np.uint8)


def _perm(seed: bytes, m: int) -> np.ndarray:
    """Block order from the header seed. Built on AES-CTR so it is identical on every machine and numpy version."""
    key = hashlib.sha256(b"waveforge-shuffle" + seed).digest()
    return np.argsort(np.frombuffer(_keystream(key, bytes(16), 8 * m).tobytes(), "<u8"), kind="stable")


def _filter(a: np.ndarray, sr: int, fc: float, inverse: bool) -> np.ndarray:
    f = sfft.rfftfreq(len(a), 1.0 / sr)
    h = (FLOOR + (1 - FLOOR) / np.sqrt(1 + (f / fc) ** 4))[:, None]  # smooth low-pass, never reaches zero
    spec = sfft.rfft(a.astype(np.float64), axis=0)
    return sfft.irfft(spec / h if inverse else spec * h, n=len(a), axis=0)


def _encode_header(seed, n, ch, gain_exp, fc):
    raw = MAGIC + seed + struct.pack(">IBBH", n, ch, gain_exp, fc)
    raw += struct.pack(">I", zlib.crc32(raw)) + bytes(HEADER_LEN - len(raw) - 4)
    return (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) * np.float32(2.0**-15)


def read_header(x: np.ndarray):
    """Returns the header fields if x is Waveforge-muffled audio, else None."""
    flat = x.reshape(-1)[:HEADER_LEN].astype(np.float64) * 32768.0
    if flat.size < HEADER_LEN or np.max(np.abs(flat - np.round(flat))) > 1e-3:
        return None
    vals = np.round(flat) + 128
    if vals.min() < 0 or vals.max() > 255:
        return None
    raw = vals.astype(np.uint8).tobytes()
    if raw[:4] != MAGIC or struct.unpack(">I", raw[20:24])[0] != zlib.crc32(raw[:20]):
        return None
    n, ch, gain_exp, fc = struct.unpack(">IBBH", raw[12:20])
    return dict(seed=raw[4:12], n=n, ch=ch, gain=gain_exp, fc=fc)


def encrypt(x: np.ndarray, sr: int, fc: int = 300, gain_exp: int = 3) -> np.ndarray:
    n, ch = x.shape
    seed = os.urandom(8)
    m = -(-n // BLOCK)
    a = np.zeros((m * BLOCK, ch), np.float32)
    a[:n] = x
    a = a.reshape(m, BLOCK, ch)[_perm(seed, m)].reshape(-1, ch)
    y = (_filter(a, sr, fc, inverse=False) * 2.0**-gain_exp).astype(np.float32)
    return np.concatenate([_encode_header(seed, n, ch, gain_exp, fc), y.reshape(-1)]).reshape(-1, ch)


def decrypt(x: np.ndarray, sr: int):
    """Returns (audio, steps). steps is a human-readable log of what was reversed."""
    h = read_header(x)
    if h is None:
        raise ValueError("No Waveforge header found, so this audio can't be decrypted.\n\n"
                         "Only audio encrypted by Waveforge (and saved as an unaltered 32-bit float WAV) can be restored. "
                         "Static or muffling from any other source has lost its information for good.")
    if x.shape[1] != h["ch"]:
        raise ValueError("Channel count does not match the header. The file was altered.")
    m = -(-h["n"] // BLOCK)
    body = x.reshape(-1)[HEADER_LEN:]
    if body.size != m * BLOCK * h["ch"]:
        raise ValueError("Audio length does not match the header. The file was trimmed or altered.")
    steps = [f"Header found: {h['n']:,} samples, {h['ch']} channel(s), muffled at {h['fc']} Hz"]
    a = body.reshape(-1, h["ch"]).astype(np.float64) * 2.0 ** h["gain"]
    steps.append(f"Level restored (+{6.02 * h['gain']:.0f} dB)")
    a = _filter(a, sr, h["fc"], inverse=True)
    steps.append("Muffling removed, high frequencies boosted back")
    a = a.reshape(m, BLOCK, h["ch"])
    out = np.empty_like(a)
    out[_perm(h["seed"], m)] = a
    steps.append(f"{m:,} blocks put back in order")
    out = np.ascontiguousarray(out.reshape(-1, h["ch"])[: h["n"]], dtype=np.float32)
    steps.append(f"Done: peak {20 * np.log10(max(float(np.max(np.abs(out))), 1e-9)):.1f} dBFS, clear again")
    return out, steps


# --------------------------------------------------------------------------- analysis
def stats(x: np.ndarray, sr: int) -> dict:
    mono = x.mean(axis=1)
    db = lambda v: 20 * np.log10(max(float(v), 1e-9))
    f, p = signal.welch(mono, sr, nperseg=min(8192, len(mono)))
    dom = float(f[np.argmax(p[1:]) + 1]) if len(p) > 2 else 0.0
    return dict(duration=len(x) / sr, sr=sr, ch=x.shape[1], peak_db=db(np.max(np.abs(x))),
                rms_db=db(np.sqrt(np.mean(x**2))), dominant=dom)


def randomness_report(x: np.ndarray, sr: int) -> dict:
    from scipy.stats import kurtosis

    h = read_header(x)
    body = x.reshape(-1)[HEADER_LEN:] if h else x.reshape(-1)
    f, psd = signal.welch(x.mean(axis=1), sr, nperseg=min(4096, len(x)))
    psd = psd + 1e-20
    flatness = float(np.exp(np.mean(np.log(psd))) / np.mean(psd))
    rolloff = float(f[min(np.searchsorted(np.cumsum(psd) / psd.sum(), 0.95), len(f) - 1)])
    kurt = float(kurtosis(body[:2_000_000])) if body.size > 8 else 0.0
    rms_db = 20 * np.log10(max(float(np.sqrt(np.mean(body.astype(np.float64) ** 2))), 1e-9))
    noisy = flatness > 0.5 and kurt < 1.5
    muffled = rolloff < 600 and not noisy
    if h:
        verdict = f"Waveforge muffled audio detected (cutoff {h['fc']} Hz). Press Decrypt to restore it."
    elif noisy:
        verdict = "Looks like static, but there is no Waveforge header, so it cannot be restored here."
    elif muffled:
        verdict = "Sounds muffled, but there is no Waveforge header, so it cannot be restored here."
    else:
        verdict = "Looks like normal, unencrypted audio."
    return dict(header=h is not None, noisy=noisy, muffled=muffled, flatness=flatness, kurtosis=kurt, rolloff=rolloff,
                rms_db=rms_db, verdict=verdict)


# --------------------------------------------------------------------------- restore: de-muffle and denoise any audio
def detect_bandwidth(x: np.ndarray, sr: int):
    """Highest frequency that still holds real content (above it there is only the noise floor)."""
    f, p = signal.welch(x.mean(axis=1), sr, nperseg=min(4096, len(x)))
    db = 10 * np.log10(p + 1e-18)
    top = db[f > 0.85 * sr / 2]
    floor = float(np.median(top)) if top.size else float(db.min())
    above = np.where(ndimage.uniform_filter1d(db, 5) > floor + 8)[0]
    edge = float(f[above[-1]]) if above.size else sr / 2
    return max(edge, 1000.0), floor


def denoise(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Spectral subtraction: learns the steady noise floor of each frequency and turns it down."""
    if amount <= 0:
        return x
    out = []
    for c in range(x.shape[1]):
        _, _, Z = signal.stft(x[:, c], sr, nperseg=1024, noverlap=768)
        mag = np.abs(Z)
        noise = np.percentile(mag, 10, axis=1, keepdims=True)
        gain = np.clip(1 - 2.0 * amount * noise / (mag + 1e-12), 0.12, 1.0)
        gain = ndimage.uniform_filter(gain, size=(1, 3))
        y = signal.istft(Z * gain, sr, nperseg=1024, noverlap=768)[1]
        out.append(np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)])
    return np.stack(out, axis=1).astype(np.float32)


def enhance(x: np.ndarray, sr: int, demuffle: float = 0.6, noise: float = 0.4, normalize: bool = True) -> np.ndarray:
    """De-muffle by lifting the highs up to the point where the recording still has content, after reducing noise."""
    y = denoise(x, sr, noise)
    if demuffle > 0:
        edge = min(detect_bandwidth(x, sr)[0], 0.45 * sr)
        f = sfft.rfftfreq(len(y), 1.0 / sr)
        lo = 400.0
        up = np.clip(np.log2(np.maximum(f, 1) / lo) / max(np.log2(edge / lo), 0.5), 0, 1)
        up = up * up * (3 - 2 * up)
        fade = np.where(f <= edge, 1.0, np.clip(1 - np.log2(np.maximum(f, 1) / edge) / 0.5, 0, 1))
        g = 10 ** (24 * demuffle * up * fade / 20)
        y = sfft.irfft(sfft.rfft(y.astype(np.float64), axis=0) * g[:, None], n=len(y), axis=0)
    if normalize:
        m = float(np.max(np.abs(y)))
        if m > 1e-9:
            y = y * (0.9 / m)
    return y.astype(np.float32)


# --------------------------------------------------------------------------- words drawn in the spectrogram
_N_FFT, _HOP = 2048, 512


def _stft(y):
    return signal.stft(y, nperseg=_N_FFT, noverlap=_N_FFT - _HOP, window="hann", boundary="zeros", padded=True)[2]


def _istft(Z):
    return signal.istft(Z, nperseg=_N_FFT, noverlap=_N_FFT - _HOP, window="hann", boundary=True)[1]


def _text_mask(text: str, w: int, h: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)

    def make(sz):
        for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Helvetica.ttc"):
            try:
                return ImageFont.truetype(name, sz)
            except OSError:
                pass
        return ImageFont.load_default(size=sz)

    size = h
    while size > 8:
        font = make(size)
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        if r - l <= w * 0.94 and b - t <= h * 0.8:
            break
        size -= 3
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    d.text(((w - (r - l)) / 2 - l, (h - (b - t)) / 2 - t), text, fill=255, font=font)
    a = np.asarray(img, np.float32) / 255
    return np.flipud(ndimage.gaussian_filter(a, 0.7))


def embed_spectrum_text(x, sr, text, f_lo, f_hi, start, dur, level):
    nyq = sr / 2
    f_hi = min(f_hi, nyq * 0.98)
    nb = _N_FFT // 2 + 1
    k_lo, k_hi = int(f_lo / nyq * (nb - 1)), int(f_hi / nyq * (nb - 1))
    if k_hi - k_lo < 16:
        raise ValueError("Frequency band too narrow for this sample rate.")
    frames = int(dur * sr / _HOP) + 1
    mag = np.zeros((nb, frames), np.float32)
    mag[k_lo:k_hi] = _text_mask(text, frames, k_hi - k_lo)
    Z = mag * np.exp(2j * np.pi * np.random.default_rng(1).random(mag.shape))
    for _ in range(24):  # Griffin-Lim: find a real signal whose spectrogram matches the picture
        Zy = np.zeros_like(Z)
        S = _stft(_istft(Z))
        r, c = min(S.shape[0], Z.shape[0]), min(S.shape[1], Z.shape[1])
        Zy[:r, :c] = S[:r, :c]
        Z = mag * np.exp(1j * np.angle(Zy))
    y = _istft(Z)
    y = (y / (np.max(np.abs(y)) + 1e-9) * level).astype(np.float32)
    fade = min(len(y) // 4, int(0.06 * sr))  # soft edges so it never clicks
    if fade > 1:
        ramp = np.hanning(2 * fade)[:fade].astype(np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    s = int(start * sr)
    out = np.zeros((max(len(x), s + len(y)), x.shape[1]), np.float32)
    out[: len(x)] = x
    out[s : s + len(y)] += y[:, None]
    return limit(out)