"""Waveforge - Audio Lab. Run:  python app.py"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import matplotlib
import numpy as np
import soundfile as sf
from scipy import signal

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import dsp  # noqa: E402

try:
    import sounddevice as sd
except Exception:  # PortAudio missing
    sd = None

# ------------------------------------------------------------------ themes
def _pal(mode, BG, SIDEBAR, PANEL, PANEL2, BORDER, TEXT, MUTED, ACCENT, ACCENT_H, CYAN, CANVAS, CMAP="magma",
         GOOD="#34d399", WARN="#fbbf24", BAD="#f87171", DANGER_BG="#3a1d25", DANGER_HV="#53262f"):
    return dict(mode=mode, BG=BG, SIDEBAR=SIDEBAR, PANEL=PANEL, PANEL2=PANEL2, BORDER=BORDER, TEXT=TEXT, MUTED=MUTED,
                ACCENT=ACCENT, ACCENT_H=ACCENT_H, CYAN=CYAN, CANVAS=CANVAS, CMAP=CMAP, GOOD=GOOD, WARN=WARN, BAD=BAD,
                DANGER_BG=DANGER_BG, DANGER_HV=DANGER_HV)


THEMES = {
    "Midnight Violet": _pal("dark", "#0b0e14", "#10141c", "#151a24", "#1b2230", "#262f40", "#e6eaf2", "#8a94a7",
                            "#7c5cff", "#6a49f0", "#22d3ee", "#0b0e14"),
    "Paper & Orange": _pal("light", "#faf7f2", "#f2ede5", "#ffffff", "#f4efe8", "#e4dccf", "#2a2118", "#8b7d6e",
                           "#f26a0f", "#d95a05", "#c2410c", "#fffaf3", CMAP="YlOrBr", GOOD="#16a34a", WARN="#d97706",
                           BAD="#dc2626", DANGER_BG="#fde8e3", DANGER_HV="#fbd4cb"),
    "Ocean": _pal("dark", "#07111c", "#0b1a29", "#102338", "#16304a", "#1f3d5c", "#e4f0fb", "#7f9bb5",
                  "#2f8cff", "#1e74e0", "#2dd4bf", "#06101a", CMAP="viridis"),
    "Emerald": _pal("dark", "#08120e", "#0c1a14", "#112219", "#173125", "#234a37", "#e6f4ec", "#80a08f",
                    "#10b981", "#059669", "#a3e635", "#070f0b", CMAP="viridis"),
    "Ember": _pal("dark", "#120e0b", "#1a1410", "#221a14", "#2d2219", "#40301f", "#f6ece2", "#a89580",
                  "#ff7a1a", "#e8650a", "#ffc247", "#0e0a07", CMAP="inferno"),
    "Rose": _pal("dark", "#140b12", "#1c1018", "#251520", "#321c2b", "#472840", "#f8e8f1", "#b08aa2",
                 "#ec4899", "#db2777", "#38bdf8", "#0f070c", CMAP="plasma"),
}
DEFAULT_THEME = "Midnight Violet"
CONFIG = Path.home() / ".waveforge.json"
THEME_NAME = ""


def _saved_theme():
    try:
        name = json.loads(CONFIG.read_text()).get("theme")
        return name if name in THEMES else DEFAULT_THEME
    except Exception:  # noqa: BLE001
        return DEFAULT_THEME


def save_theme(name):
    try:
        CONFIG.write_text(json.dumps({"theme": name}))
    except OSError:
        pass


def apply_theme(name):
    """Rebinds the module-level colour names; widgets read them when they are built."""
    global THEME_NAME
    pal = THEMES[name]
    THEME_NAME = name
    globals().update({k: v for k, v in pal.items() if k != "mode"})
    ctk.set_appearance_mode(pal["mode"])
    matplotlib.rcParams.update({
        "figure.facecolor": pal["PANEL"], "axes.facecolor": pal["CANVAS"], "axes.edgecolor": pal["BORDER"],
        "axes.labelcolor": pal["MUTED"], "text.color": pal["TEXT"], "xtick.color": pal["MUTED"],
        "ytick.color": pal["MUTED"], "grid.color": pal["BORDER"], "grid.alpha": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9,
    })


ctk.set_default_color_theme("dark-blue")
apply_theme(_saved_theme())


def fmt_time(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:04.1f}"


class Clip:
    def __init__(self, data, sr, name, note=""):
        self.data, self.sr, self.name, self.note = data, sr, name, note

    @property
    def duration(self):
        return len(self.data) / self.sr


# ------------------------------------------------------------------ small widgets
def font(size=13, weight="normal"):
    return ctk.CTkFont(size=size, weight=weight)


def opt(parent, **kw):
    for k, v in dict(fg_color=PANEL2, button_color=BORDER, button_hover_color=ACCENT, dropdown_fg_color=PANEL,
                     dropdown_hover_color=PANEL2, dropdown_text_color=TEXT, text_color=TEXT).items():
        kw.setdefault(k, v)
    return ctk.CTkOptionMenu(parent, **kw)


def card(parent, title=None, sub=None, wrap=420):
    f = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER)
    if title:
        ctk.CTkLabel(f, text=title, font=font(15, "bold"), text_color=TEXT).pack(anchor="w", padx=20, pady=(18, 0))
    if sub:
        ctk.CTkLabel(f, text=sub, font=font(12), text_color=MUTED, wraplength=wrap, justify="left").pack(
            anchor="w", padx=20, pady=(3, 0))
    return f


def button(parent, text, cmd, kind="primary", **kw):
    colors = {"primary": (ACCENT, ACCENT_H, "#fff"), "ghost": (PANEL2, BORDER, TEXT), "danger": (DANGER_BG, DANGER_HV, BAD)}
    fg, hv, tc = colors[kind]
    return ctk.CTkButton(parent, text=text, command=cmd, fg_color=fg, hover_color=hv, text_color=tc,
                         corner_radius=10, height=kw.pop("height", 38), font=font(13, "bold"), **kw)


def entry(parent, placeholder="", show=None, **kw):
    return ctk.CTkEntry(parent, placeholder_text=placeholder, show=show, fg_color=PANEL2, border_color=BORDER,
                        border_width=1, corner_radius=10, height=38, text_color=TEXT, **kw)


class Slider(ctk.CTkFrame):
    def __init__(self, master, label, lo, hi, value, fmt="{:.2f}", steps=None, command=None):
        super().__init__(master, fg_color="transparent")
        self.fmt, self.cb = fmt, command
        self.var = tk.DoubleVar(value=value)
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, text_color=MUTED, font=font(12)).pack(side="left")
        self.val = ctk.CTkLabel(top, text=fmt.format(value), text_color=TEXT, font=font(12, "bold"))
        self.val.pack(side="right")
        self.s = ctk.CTkSlider(self, from_=lo, to=hi, variable=self.var, number_of_steps=steps, command=self._chg,
                               progress_color=ACCENT, button_color=CYAN, button_hover_color=CYAN, fg_color=BORDER)
        self.s.pack(fill="x", pady=(6, 0))

    def _chg(self, v):
        self.val.configure(text=self.fmt.format(v))
        if self.cb:
            self.cb(v)

    def get(self):
        return float(self.var.get())

    def set(self, v):
        self.var.set(v)
        self.val.configure(text=self.fmt.format(v))

    def enable(self, on):
        self.s.configure(state="normal" if on else "disabled")


class PageBase(ctk.CTkScrollableFrame):
    def __init__(self, master, app, title, sub):
        super().__init__(master, fg_color="transparent", scrollbar_button_color=PANEL2)
        self.app = app
        self.grid_columnconfigure((0, 1), weight=1, uniform="col")
        ctk.CTkLabel(self, text=title, font=font(26, "bold"), text_color=TEXT).grid(
            row=0, column=0, columnspan=2, sticky="w", padx=6)
        ctk.CTkLabel(self, text=sub, font=font(13), text_color=MUTED, wraplength=900, justify="left").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 16))

    def on_show(self): ...
    def on_clip(self): ...


# ------------------------------------------------------------------ transport bar (always visible)
class Transport(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color=SIDEBAR, corner_radius=0, height=92)
        self.app, self.pos, self.playing, self.t0, self.off = app, 0.0, False, 0.0, 0.0
        self.grid_columnconfigure(2, weight=1)
        self.play_btn = ctk.CTkButton(self, text="▶", width=46, height=46, corner_radius=23, fg_color=ACCENT,
                                      hover_color=ACCENT_H, font=font(18), command=self.toggle)
        self.play_btn.grid(row=0, column=0, rowspan=2, padx=(20, 8), pady=18)
        ctk.CTkButton(self, text="■", width=36, height=36, corner_radius=18, fg_color=PANEL2, hover_color=BORDER,
                      text_color=TEXT, font=font(14), command=self.stop).grid(row=0, column=1, rowspan=2, padx=(0, 14))
        self.canvas = tk.Canvas(self, height=56, bg=CANVAS, highlightthickness=1, highlightbackground=BORDER)
        self.canvas.grid(row=0, column=2, rowspan=2, sticky="ew", padx=6, pady=18)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.seek)
        self.canvas.bind("<B1-Motion>", self.seek)
        self.time = ctk.CTkLabel(self, text="0:00.0 / 0:00.0", font=ctk.CTkFont(family="Courier", size=13),
                                 text_color=TEXT, width=160)
        self.time.grid(row=0, column=3, padx=(10, 20), pady=(22, 0), sticky="s")
        self.status = ctk.CTkLabel(self, text="Ready", text_color=MUTED, font=font(12), width=160)
        self.status.grid(row=1, column=3, padx=(10, 20), pady=(0, 22), sticky="n")
        self.progress = ctk.CTkProgressBar(self, mode="indeterminate", width=140, height=5, progress_color=CYAN, fg_color=BORDER)
        self.head = None

    # drawing ---------------------------------------------------------
    def draw(self):
        c, clip = self.canvas, self.app.clip
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10:
            return
        if clip is None:
            c.create_text(w / 2, h / 2, text="Import audio to begin", fill=MUTED, font=("TkDefaultFont", 11))
            return
        x = clip.data.mean(axis=1)
        n = len(x)
        cols = min(w, n)
        idx = np.linspace(0, n, cols + 1).astype(int)[:-1]
        mn, mx = np.minimum.reduceat(x, idx), np.maximum.reduceat(x, idx)
        mid, amp = h / 2, h / 2 - 3
        for i in range(cols):
            px = i * w / cols
            c.create_line(px, mid - mx[i] * amp - 0.5, px, mid - mn[i] * amp + 0.5, fill=ACCENT)
        self.head = c.create_line(0, 0, 0, h, fill=CYAN, width=2)
        self.update_head()

    def update_head(self):
        clip = self.app.clip
        if clip is None or self.head is None:
            return
        w = self.canvas.winfo_width()
        x = self.pos / clip.duration * w
        self.canvas.coords(self.head, x, 0, x, self.canvas.winfo_height())
        self.time.configure(text=f"{fmt_time(self.pos)} / {fmt_time(clip.duration)}")

    # playback --------------------------------------------------------
    def new_clip(self):
        self.stop()
        self.draw()
        clip = self.app.clip
        self.time.configure(text=f"0:00.0 / {fmt_time(clip.duration) if clip else '0:00.0'}")

    def toggle(self):
        clip = self.app.clip
        if clip is None:
            return
        if sd is None:
            messagebox.showerror("Waveforge", "Playback needs the 'sounddevice' package (and PortAudio).")
            return
        if self.playing:
            self.pos = min(clip.duration, self.off + time.time() - self.t0)
            sd.stop()
            self._set_playing(False)
            return
        i = int(self.pos * clip.sr)
        if i >= len(clip.data) - 1:
            i, self.pos = 0, 0.0
        sd.play(clip.data[i:], clip.sr)
        self.off, self.t0 = i / clip.sr, time.time()
        self._set_playing(True)
        self._tick()

    def _set_playing(self, on):
        self.playing = on
        self.play_btn.configure(text="❚❚" if on else "▶")

    def _tick(self):
        if not self.playing:
            return
        clip = self.app.clip
        pos = self.off + time.time() - self.t0
        if clip is None or pos >= clip.duration:
            self.stop()
            return
        self.pos = pos
        self.update_head()
        self.after(40, self._tick)

    def stop(self):
        if sd is not None:
            sd.stop()
        self._set_playing(False)
        self.pos = 0.0
        self.update_head()

    def seek(self, e):
        clip = self.app.clip
        if clip is None:
            return
        self.pos = max(0.0, min(1.0, e.x / max(1, self.canvas.winfo_width()))) * clip.duration
        if self.playing:
            self._set_playing(False)
            self.toggle()
        else:
            self.update_head()


# ------------------------------------------------------------------ pages
class AnalyzerPage(ctk.CTkFrame):
    CMAPS = ["magma", "inferno", "viridis", "turbo", "plasma", "YlOrBr"]

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app, self.dirty = app, True
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text="Visual Analyzer", font=font(26, "bold")).grid(row=0, column=0, sticky="w", padx=6)
        ctk.CTkLabel(self, text="Scroll to zoom time, drag to pan, double-click to reset. Works on whatever is loaded, "
                     "including encrypted audio and text hidden in the spectrum.", font=font(13), text_color=MUTED).grid(
            row=1, column=0, sticky="w", padx=6, pady=(2, 10))

        self.tabs = ctk.CTkTabview(self, fg_color=PANEL, corner_radius=16, border_width=1, border_color=BORDER,
                                   segmented_button_selected_color=ACCENT, segmented_button_selected_hover_color=ACCENT_H,
                                   segmented_button_unselected_color=PANEL2, segmented_button_fg_color=PANEL2, text_color=TEXT,
                                   command=self.render)
        self.tabs.grid(row=2, column=0, sticky="nsew", pady=(0, 10))
        self.figs, self.canvases = {}, {}
        for name in ("Waveform", "Spectrogram", "Spectrum"):
            tab = self.tabs.add(name)
            if name == "Spectrogram":
                bar = ctk.CTkFrame(tab, fg_color="transparent")
                bar.pack(fill="x", pady=(0, 4))
                ctk.CTkLabel(bar, text="FFT size", text_color=MUTED).pack(side="left", padx=(4, 6))
                self.fft = opt(bar, values=["512", "1024", "2048", "4096", "8192"], width=90,
                                             fg_color=PANEL2, button_color=BORDER, command=lambda _: self.render())
                self.fft.set("2048")
                self.fft.pack(side="left")
                ctk.CTkLabel(bar, text="Colors", text_color=MUTED).pack(side="left", padx=(16, 6))
                self.cmap = opt(bar, values=self.CMAPS, width=110, fg_color=PANEL2, button_color=BORDER,
                                              command=lambda _: self.render())
                self.cmap.set(CMAP)
                self.cmap.pack(side="left")
            fig = Figure(figsize=(8, 4), dpi=100, layout="constrained")
            cv = FigureCanvasTkAgg(fig, master=tab)
            cv.get_tk_widget().configure(bg=PANEL)
            cv.get_tk_widget().pack(fill="both", expand=True)
            self.figs[name], self.canvases[name] = fig, cv
            if name != "Spectrum":
                self._interactive(cv)

        stats = ctk.CTkFrame(self, fg_color="transparent")
        stats.grid(row=3, column=0, sticky="ew")
        self.stat = {}
        for i, key in enumerate(("Duration", "Sample rate", "Channels", "Peak", "RMS", "Dominant freq")):
            stats.grid_columnconfigure(i, weight=1, uniform="s")
            c = card(stats)
            c.grid(row=0, column=i, padx=4, sticky="ew")
            ctk.CTkLabel(c, text=key.upper(), font=font(10, "bold"), text_color=MUTED).pack(anchor="w", padx=14, pady=(10, 0))
            self.stat[key] = ctk.CTkLabel(c, text="-", font=font(16, "bold"), text_color=TEXT)
            self.stat[key].pack(anchor="w", padx=14, pady=(0, 10))

    # interaction -------------------------------------------------------
    def _interactive(self, cv):
        st = {}

        def scroll(e):
            if e.inaxes is None or e.xdata is None:
                return
            x0, x1 = e.inaxes.get_xlim()
            k = 0.8 if e.button == "up" else 1.25
            e.inaxes.set_xlim(e.xdata - (e.xdata - x0) * k, e.xdata + (x1 - e.xdata) * k)
            cv.draw_idle()

        def press(e):
            if e.dblclick and e.inaxes is not None:
                clip = self.app.clip
                if clip:
                    e.inaxes.set_xlim(0, clip.duration)
                    cv.draw_idle()
            elif e.inaxes is not None and e.button == 1:
                st["last"], st["ax"] = e.x, e.inaxes

        def move(e):
            ax = st.get("ax")
            if ax is None or e.x is None:
                return
            x0, x1 = ax.get_xlim()
            dx = (e.x - st["last"]) * (x1 - x0) / ax.bbox.width
            ax.set_xlim(x0 - dx, x1 - dx)
            st["last"] = e.x
            cv.draw_idle()

        cv.mpl_connect("scroll_event", scroll)
        cv.mpl_connect("button_press_event", press)
        cv.mpl_connect("motion_notify_event", move)
        cv.mpl_connect("button_release_event", lambda e: st.pop("ax", None))

    def select(self, name):
        self.tabs.set(name)
        self.render()

    # rendering ---------------------------------------------------------
    def on_show(self):
        if self.dirty:
            self.refresh()

    def on_clip(self):
        self.dirty = True
        if self.winfo_ismapped():
            self.refresh()

    def refresh(self):
        self.dirty = False
        clip = self.app.clip
        if clip is None:
            for v in self.stat.values():
                v.configure(text="-")
        else:
            s = dsp.stats(clip.data, clip.sr)
            vals = {"Duration": fmt_time(s["duration"]), "Sample rate": f"{s['sr'] / 1000:.1f} kHz",
                    "Channels": "Stereo" if s["ch"] == 2 else "Mono", "Peak": f"{s['peak_db']:.1f} dB",
                    "RMS": f"{s['rms_db']:.1f} dB", "Dominant freq": f"{s['dominant']:.0f} Hz"}
            for k, v in vals.items():
                self.stat[k].configure(text=v)
        for name in self.figs:
            self.figs[name].clear()
            self.canvases[name].draw_idle()
        self.render()

    def render(self, *_):
        name = self.tabs.get()
        fig, clip = self.figs[name], self.app.clip
        fig.clear()
        if clip is None or len(clip.data) < 256:
            fig.text(0.5, 0.5, "Import audio to begin", ha="center", color=MUTED, fontsize=13)
            self.canvases[name].draw_idle()
            return
        x, sr, dur = clip.data, clip.sr, clip.duration
        if name == "Waveform":
            axes = fig.subplots(x.shape[1], 1, sharex=True, squeeze=False)[:, 0]
            n = len(x)
            idx = np.linspace(0, n, min(n, 4000) + 1).astype(int)[:-1]
            for c, ax in enumerate(axes):
                mn, mx = np.minimum.reduceat(x[:, c], idx), np.maximum.reduceat(x[:, c], idx)
                ax.fill_between(idx / sr, mn, mx, color=ACCENT, lw=0)
                ax.axhline(0, color=BORDER, lw=0.6)
                ax.set_ylim(-1, 1)
                ax.set_ylabel(("L", "R")[c] if x.shape[1] == 2 else "Amp")
                ax.grid(True, axis="x")
            axes[-1].set_xlabel("Time (s)")
            axes[0].set_xlim(0, dur)
        elif name == "Spectrogram":
            mono = x.mean(axis=1)
            nfft = min(int(self.fft.get()), 2 ** int(np.log2(len(mono))))
            hop = min(nfft, max(nfft // 4, len(mono) // 1500))
            _, _, S = signal.spectrogram(mono, sr, nperseg=nfft, noverlap=nfft - hop, window="hann")
            db = 10 * np.log10(S + 1e-12)
            ax = fig.add_subplot(111)
            im = ax.imshow(db, origin="lower", aspect="auto", extent=[0, dur, 0, sr / 2000], cmap=self.cmap.get(),
                           vmin=db.max() - 90, vmax=db.max(), interpolation="nearest")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (kHz)")
            fig.colorbar(im, ax=ax, label="dB", pad=0.01)
        else:
            f, p = signal.welch(x.mean(axis=1), sr, nperseg=min(8192, len(x)))
            ax = fig.add_subplot(111)
            db = 10 * np.log10(p[1:] + 1e-15)
            ax.semilogx(f[1:], db, color=CYAN, lw=1.2)
            ax.fill_between(f[1:], db, db.min() - 5, color=CYAN, alpha=0.12)
            ax.set_xlim(20, sr / 2)
            ax.set_ylim(max(db.min() - 5, db.max() - 130), db.max() + 8)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Power (dB)")
            ax.grid(True, which="both")
        self.canvases[name].draw_idle()


class ManipulatePage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Manipulate", "Change the speed of your audio, or play it backwards.")
        c = card(self, "Speed", "Below 1× slows the audio down, above 1× speeds it up. By default pitch follows speed "
                 "like a tape machine; switch on pitch preservation to change tempo only.")
        c.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        self.speed = Slider(c, "Speed factor", 0.25, 4.0, 1.0, "{:.2f}×", steps=375)
        self.speed.pack(fill="x", padx=20, pady=(16, 6))
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=6)
        for v in (0.5, 0.75, 1.25, 1.5, 2.0):
            button(row, f"{v:g}×", lambda v=v: self.speed.set(v), "ghost", width=56, height=30).pack(side="left", padx=(0, 6))
        self.keep = ctk.CTkSwitch(c, text="Preserve pitch (time-stretch)", progress_color=ACCENT, text_color=TEXT)
        self.keep.pack(anchor="w", padx=20, pady=10)
        button(c, "Apply speed change", self.apply_speed).pack(fill="x", padx=20, pady=(6, 20))

        r = card(self, "Reverse", "Flip the audio back to front. Reversing twice restores the original exactly.")
        r.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        button(r, "Reverse audio", lambda: app.apply(lambda x, sr: dsp.reverse(x), "reversed", "Reversing…")).pack(
            fill="x", padx=20, pady=(24, 20))

    def apply_speed(self):
        f, keep = self.speed.get(), bool(self.keep.get())
        self.app.apply(lambda x, sr: dsp.change_speed(x, f, keep), f"{f:.2f}x speed", "Changing speed…")


class VoicePage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Voice Changer", "Pick a character, then apply it to the loaded audio.")
        c = card(self, "Presets")
        c.grid(row=2, column=0, columnspan=2, sticky="ew", padx=6, pady=6)
        grid = ctk.CTkFrame(c, fg_color="transparent")
        grid.pack(fill="x", padx=14, pady=(10, 16))
        self.sel, self.btns = tk.StringVar(value="Chipmunk"), {}
        for i, (name, (desc, _)) in enumerate(dsp.PRESETS.items()):
            grid.grid_columnconfigure(i % 4, weight=1, uniform="p")
            b = ctk.CTkButton(grid, text=f"{name}\n{desc}", height=64, corner_radius=12, font=font(12, "bold"),
                              command=lambda n=name: self.choose(n))
            b.grid(row=i // 4, column=i % 4, padx=5, pady=5, sticky="ew")
            self.btns[name] = b
        c2 = card(self, "Custom pitch", "Active when 'Custom Pitch' is selected. 12 semitones = one octave.")
        c2.grid(row=3, column=0, sticky="nsew", padx=6, pady=6)
        self.semi = Slider(c2, "Pitch shift", -12, 12, 0, "{:+.0f} st", steps=24)
        self.semi.pack(fill="x", padx=20, pady=(14, 20))
        c3 = card(self, "Apply")
        c3.grid(row=3, column=1, sticky="nsew", padx=6, pady=6)
        button(c3, "Transform voice", self.run).pack(fill="x", padx=20, pady=(16, 20))
        self.choose("Chipmunk")

    def choose(self, name):
        self.sel.set(name)
        for n, b in self.btns.items():
            b.configure(fg_color=ACCENT if n == name else PANEL2, hover_color=ACCENT_H if n == name else BORDER,
                        text_color="#fff" if n == name else TEXT)
        self.semi.enable(name == "Custom Pitch")

    def run(self):
        name, st = self.sel.get(), self.semi.get()
        self.app.apply(lambda x, sr: dsp.voice(x, sr, name, st), name.lower(), f"Applying {name}…")


class RestorePage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Restore & Clarify",
                         "Make muffled or noisy recordings clearer. Works on any audio, not only Waveforge files.")
        c = card(self, "Clarify")
        c.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        self.info = ctk.CTkLabel(c, text="Load audio to measure how much real content it has.", text_color=MUTED,
                                 font=font(12, "bold"), wraplength=420, justify="left")
        self.info.pack(anchor="w", padx=20, pady=(14, 6))
        self.demuffle = Slider(c, "De-muffle (lift the highs)", 0, 100, 60, "{:.0f}%", steps=100)
        self.demuffle.pack(fill="x", padx=20, pady=8)
        self.noise = Slider(c, "Noise reduction", 0, 100, 40, "{:.0f}%", steps=100)
        self.noise.pack(fill="x", padx=20, pady=8)
        self.norm = ctk.CTkSwitch(c, text="Normalize volume", progress_color=ACCENT, text_color=TEXT)
        self.norm.select()
        self.norm.pack(anchor="w", padx=20, pady=8)
        button(c, "Apply", self.run).pack(fill="x", padx=20, pady=(8, 20))
        n = card(self, "What to expect",
                 "• The tool measures where the recording stops holding real sound and lifts the highs only up to that point.\n"
                 "• Anything above it is empty or noise, so it is never boosted.\n"
                 "• Old or heavily band-limited recordings (radio, phone, historic broadcasts) get clearer and brighter, "
                 "but missing frequencies cannot be brought back.\n"
                 "• Heavy noise reduction can make voices sound watery. Start around 30–50%.\n"
                 "• It can't reveal words that were never captured in the recording.", wrap=400)
        n.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        ctk.CTkLabel(n, text="", height=10).pack()

    def on_show(self):
        clip = self.app.clip
        if clip is None or len(clip.data) < 256:
            return self.info.configure(text="Load audio to measure how much real content it has.", text_color=MUTED)
        edge, _ = dsp.detect_bandwidth(clip.data, clip.sr)
        usable = edge >= 0.9 * clip.sr / 2 * 0.9
        self.info.configure(text=f"Real content reaches about {edge / 1000:.1f} kHz"
                                 + (" (full bandwidth, little to restore)." if usable else
                                    f". Above that is only noise, so the lift stops at {edge / 1000:.1f} kHz."),
                            text_color=TEXT)

    on_clip = on_show

    def run(self):
        dm, nz, norm = self.demuffle.get() / 100, self.noise.get() / 100, bool(self.norm.get())
        self.app.apply(lambda x, sr: dsp.enhance(x, sr, dm, nz, norm), "restored", "Restoring…",
                       after=lambda: self.app.show("analyzer", "Spectrogram"))


class EncryptPage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Encrypt Audio",
                         "Make your audio sound muffled and quiet, as if heard through a thick wall. No password needed.")
        c = card(self, "Settings")
        c.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        ctk.CTkLabel(c, text="Muffling", text_color=MUTED, font=font(12)).pack(anchor="w", padx=20, pady=(16, 4))
        self.muffle = opt(c, values=list(dsp.MUFFLE), height=36)
        self.muffle.pack(fill="x", padx=20)
        ctk.CTkLabel(c, text="Volume", text_color=MUTED, font=font(12)).pack(anchor="w", padx=20, pady=(14, 4))
        self.volume = opt(c, values=list(dsp.VOLUME), height=36)
        self.volume.pack(fill="x", padx=20)
        button(c, "Encrypt audio", self.run).pack(fill="x", padx=20, pady=(20, 20))
        i1 = card(self, "What happens to the sound",
                  "• Short blocks of audio are shuffled, so rhythm and words fall apart.\n"
                  "• A heavy low-pass filter removes the highs, leaving a dull, muffled rumble.\n"
                  "• The volume is lowered.\n"
                  "• Everything needed to undo it is stored inside the file, so any copy of Waveforge can decrypt it. "
                  "This hides audio from casual listening; it is not secret-keeping.\n"
                  "• Export is saved as a 32-bit float WAV so nothing is lost. MP3, OGG and 16-bit files cannot be decrypted.",
                  wrap=400)
        i1.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        ctk.CTkLabel(i1, text="", height=10).pack()

    def run(self):
        fc, gain = dsp.MUFFLE[self.muffle.get()], dsp.VOLUME[self.volume.get()]
        self.app.apply(lambda x, sr: dsp.encrypt(x, sr, fc, gain), "encrypted", "Encrypting…")


class DecryptPage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Decrypt Audio",
                         "Import muffled audio, let the analyzer identify it, then restore the original sound.")
        a = card(self, "1 · Analyze", "Checks the level and spectrum, and looks for the Waveforge header.")
        a.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        row = ctk.CTkFrame(a, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(12, 4))
        button(row, "Import audio…", app.import_audio, "ghost", width=140).pack(side="left")
        button(row, "Analyze", self.analyze, "ghost", width=100).pack(side="left", padx=8)
        self.verdict = ctk.CTkLabel(a, text="Load audio to analyze.", text_color=MUTED, wraplength=420, justify="left",
                                    font=font(13, "bold"))
        self.verdict.pack(anchor="w", padx=20, pady=(10, 4))
        self.metrics = ctk.CTkLabel(a, text="", text_color=MUTED, justify="left", font=font(12))
        self.metrics.pack(anchor="w", padx=20)
        self.fig = Figure(figsize=(4, 2), dpi=100, layout="constrained")
        self.cv = FigureCanvasTkAgg(self.fig, master=a)
        self.cv.get_tk_widget().configure(bg=PANEL, height=190)
        self.cv.get_tk_widget().pack(fill="x", padx=14, pady=(6, 14))
        d = card(self, "2 · Decrypt", "Reverses every layer in order, boosting the highs and the volume back until it is clear again.")
        d.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        button(d, "Decrypt audio", self.run).pack(fill="x", padx=20, pady=(16, 12))
        self.log = ctk.CTkLabel(d, text="", text_color=MUTED, justify="left", anchor="w", font=font(12), wraplength=400)
        self.log.pack(anchor="w", padx=20, pady=(0, 20))

    def on_show(self):
        self.analyze()

    on_clip = on_show

    def analyze(self):
        clip = self.app.clip
        self.fig.clear()
        if clip is None:
            self.verdict.configure(text="Load audio to analyze.", text_color=MUTED)
            self.metrics.configure(text="")
            return self.cv.draw_idle()
        r = dsp.randomness_report(clip.data, clip.sr)
        self.verdict.configure(text=r["verdict"], text_color=GOOD if r["header"] else WARN if r["noisy"] or r["muffled"] else TEXT)
        self.metrics.configure(text=f"Level: {r['rms_db']:.1f} dBFS (RMS)     95% of energy below: {r['rolloff']:.0f} Hz\n"
                                    f"Spectral flatness: {r['flatness']:.3f}     Waveforge header: {'found' if r['header'] else 'not found'}")
        f, p = signal.welch(clip.data.mean(axis=1), clip.sr, nperseg=min(4096, len(clip.data)))
        ax = self.fig.add_subplot(111)
        ax.semilogx(f[1:], 10 * np.log10(p[1:] + 1e-15), color=CYAN if r["header"] or r["noisy"] or r["muffled"] else ACCENT)
        ax.set_xlim(20, clip.sr / 2)
        ax.set_title("Average spectrum (dB)", fontsize=9, color=MUTED)
        ax.set_yticks([])
        ax.grid(True, which="both")
        self.cv.draw_idle()

    def run(self):
        clip = self.app.clip
        if clip is None:
            return messagebox.showinfo("Waveforge", "Import the encrypted audio first.")

        def done(res):
            data, steps = res
            self.log.configure(text="\n".join("✓ " + s for s in steps), text_color=GOOD)
            self.app.push(Clip(np.ascontiguousarray(data), clip.sr, clip.name, "decrypted"))
            self.app.status("Decrypted")

        self.app.run(lambda: dsp.decrypt(clip.data, clip.sr), done, "Decrypting…")


class WordsPage(PageBase):
    POSITIONS = {"Near-ultrasonic (18.5 kHz)": 18.5, "High (13 kHz)": 13.0, "Mid (8 kHz)": 8.0, "Low (3 kHz)": 3.0}

    def __init__(self, master, app):
        super().__init__(master, app, "Hide Words in Spectrum",
                         "Draw text into the frequency spectrum. You will not read it, but a spectrogram will.")
        c = card(self, "Text")
        c.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        self.text = entry(c, "Words to hide, e.g. HELLO")
        self.text.pack(fill="x", padx=20, pady=(14, 8))
        self.pos = opt(c, values=list(self.POSITIONS), fg_color=PANEL2, button_color=BORDER, height=36,
                                     command=lambda v: self.center.set(self.POSITIONS[v]))
        self.pos.pack(fill="x", padx=20, pady=6)
        self.center = Slider(c, "Vertical position (center frequency)", 1.0, 21.0, 18.5, "{:.1f} kHz", steps=200)
        self.center.pack(fill="x", padx=20, pady=6)
        self.height = Slider(c, "Text height (smaller = more discreet)", 300, 6000, 1500, "{:.0f} Hz", steps=114)
        self.height.pack(fill="x", padx=20, pady=6)
        self.dur = Slider(c, "Text length", 0.5, 10, 1.5, "{:.1f} s", steps=19)
        self.dur.pack(fill="x", padx=20, pady=6)
        self.start = Slider(c, "Start position", 0, 60, 0, "{:.1f} s", steps=120)
        self.start.pack(fill="x", padx=20, pady=6)
        self.level = Slider(c, "Volume (lower = quieter)", 0.002, 0.3, 0.03, "{:.3f}", steps=149)
        self.level.pack(fill="x", padx=20, pady=6)
        button(c, "Hide words in spectrum", self.run).pack(fill="x", padx=20, pady=(10, 20))
        t = card(self, "Tips for staying discreet",
                 "• Near-ultrasonic position, a small height and a low volume make the text very hard to hear.\n"
                 "• Very small or very quiet text may need a longer FFT size in the Analyzer to read.\n"
                 "• Short words (2–10 characters) look best.\n"
                 "• With no audio loaded, a silent canvas is created for you.\n"
                 "• Needs a 44.1 kHz+ file. Export as WAV or FLAC to keep it intact.", wrap=400)
        t.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        ctk.CTkLabel(t, text="", height=10).pack()

    def run(self):
        text = self.text.get().strip()
        if not text:
            return messagebox.showwarning("Waveforge", "Type some words first.")
        ctr, hgt = self.center.get() * 1000, self.height.get()
        lo, hi = max(100.0, ctr - hgt / 2), ctr + hgt / 2
        dur, start, lvl = self.dur.get(), self.start.get(), self.level.get()
        base = None
        if self.app.clip is None:
            base = Clip(np.zeros((int(44100 * (dur + start + 1)), 1), np.float32), 44100, "Spectrum art")

        def fn(x, sr):
            if sr < 44100:
                x, sr = dsp.resample(x, sr, 44100), 44100
            return dsp.embed_spectrum_text(x, sr, text, lo, hi, start, dur, lvl), sr

        self.app.apply(fn, "spectrum text", "Drawing in spectrum…", base=base,
                       after=lambda: self.app.show("analyzer", "Spectrogram"))


class RecordPage(PageBase):
    def __init__(self, master, app):
        super().__init__(master, app, "Record",
                         "Record from a microphone straight into the editor. When you stop, the take is loaded and ready to edit.")
        self.stream, self.chunks, self.level, self.t0, self.sr, self.devs = None, [], 0.0, 0.0, 44100, {}
        c = card(self, "Input")
        c.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        self.dev = opt(c, values=["No input device found"], fg_color=PANEL2, button_color=BORDER, height=36)
        self.dev.pack(fill="x", padx=20, pady=(14, 8))
        row = ctk.CTkFrame(c, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=4)
        self.rate = opt(row, values=["44100", "48000"], width=120, fg_color=PANEL2, button_color=BORDER)
        self.rate.pack(side="left")
        self.chan = opt(row, values=["Mono", "Stereo"], width=120, fg_color=PANEL2, button_color=BORDER)
        self.chan.pack(side="left", padx=8)
        self.btn = button(c, "●  Start recording", self.toggle, height=46)
        self.btn.pack(fill="x", padx=20, pady=(14, 8))
        ctk.CTkLabel(c, text="Use 44.1 kHz or higher if you plan to use the steganography tools.", text_color=MUTED,
                     font=font(12), wraplength=400, justify="left").pack(anchor="w", padx=20, pady=(0, 20))
        m = card(self, "Live input")
        m.grid(row=2, column=1, sticky="nsew", padx=6, pady=6)
        self.timer = ctk.CTkLabel(m, text="0:00.0", font=ctk.CTkFont(family="Courier", size=40, weight="bold"), text_color=TEXT)
        self.timer.pack(pady=(16, 6))
        self.meter = ctk.CTkProgressBar(m, height=10, progress_color=GOOD, fg_color=BORDER)
        self.meter.set(0)
        self.meter.pack(fill="x", padx=20, pady=6)
        self.live = tk.Canvas(m, height=90, bg=CANVAS, highlightthickness=1, highlightbackground=BORDER)
        self.live.pack(fill="x", padx=20, pady=(6, 20))

    def on_show(self):
        if self.stream is not None:
            return
        self.devs = {}
        if sd is not None:
            try:
                for i, d in enumerate(sd.query_devices()):
                    if d["max_input_channels"] > 0:
                        self.devs[f"{i}: {d['name']}"] = (i, d["max_input_channels"])
            except Exception:  # noqa: BLE001
                pass
        names = list(self.devs) or ["No input device found"]
        self.dev.configure(values=names)
        if self.dev.get() not in names:
            default = None
            try:
                default = sd.default.device[0]
            except Exception:  # noqa: BLE001
                pass
            self.dev.set(next((n for n in names if n.startswith(f"{default}:")), names[0]))

    def toggle(self):
        self.stop() if self.stream is not None else self.start()

    def start(self):
        if sd is None:
            return messagebox.showerror("Waveforge", "Recording needs the 'sounddevice' package (and PortAudio).")
        if self.dev.get() not in self.devs:
            return messagebox.showwarning("Waveforge", "No input device found. Plug in a microphone and reopen this page.")
        idx, maxch = self.devs[self.dev.get()]
        ch, self.sr = min(2 if self.chan.get() == "Stereo" else 1, maxch), int(self.rate.get())
        self.app.transport.stop()
        self.chunks, self.level = [], 0.0

        def cb(indata, frames, t, status):
            self.chunks.append(indata.copy())
            self.level = float(np.abs(indata).max())

        try:
            self.stream = sd.InputStream(device=idx, channels=ch, samplerate=self.sr, dtype="float32", callback=cb)
            self.stream.start()
        except Exception as e:  # noqa: BLE001
            self.stream = None
            return messagebox.showerror("Waveforge", f"Could not start recording:\n{e}")
        self.t0 = time.time()
        self.btn.configure(text="■  Stop recording", fg_color=BAD, hover_color="#ef4444", text_color="#1a0b0e")
        self.app.status("Recording…")
        self._tick()

    def _tick(self):
        if self.stream is None:
            return
        self.timer.configure(text=fmt_time(time.time() - self.t0))
        self.meter.set(min(1.0, self.level))
        self.level *= 0.6
        self._draw_live()
        self.after(50, self._tick)

    def _draw_live(self):
        c = self.live
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        if w < 10 or not self.chunks:
            return
        n = self.sr * 4
        tail = np.concatenate(self.chunks[-300:]).mean(axis=1)[-n:]
        tail = np.concatenate([np.zeros(n - len(tail)), tail]) if len(tail) < n else tail
        cols = min(w, 400)
        idx = np.linspace(0, n, cols + 1).astype(int)[:-1]
        mn, mx = np.minimum.reduceat(tail, idx), np.maximum.reduceat(tail, idx)
        mid, amp = h / 2, h / 2 - 3
        for i in range(cols):
            px = i * w / cols
            c.create_line(px, mid - mx[i] * amp - 0.5, px, mid - mn[i] * amp + 0.5, fill=CYAN)

    def stop(self):
        s, self.stream = self.stream, None
        try:
            s.stop()
            s.close()
        except Exception:  # noqa: BLE001
            pass
        self.btn.configure(text="●  Start recording", fg_color=ACCENT, hover_color=ACCENT_H, text_color="#fff")
        self.meter.set(0)
        if not self.chunks:
            return
        data, self.chunks = np.ascontiguousarray(np.concatenate(self.chunks)), []
        if len(data) < self.sr // 10:
            return messagebox.showinfo("Waveforge", "That recording was too short.")
        clip = Clip(data, self.sr, time.strftime("Recording %H-%M-%S"))
        self.app.original = Clip(clip.data, clip.sr, clip.name)
        self.app.push(clip)
        self.app.status("Recording loaded")
        self.app.show("analyzer", "Waveform")


# ------------------------------------------------------------------ main window
class App(ctk.CTk):
    NAV = [("record", "●  Record"), ("analyzer", "◧  Analyzer"), ("manipulate", "⇆  Manipulate"), ("voice", "◐  Voice Changer"), ("restore", "✦  Restore"),
           ("encrypt", "◍  Encrypt"), ("decrypt", "◌  Decrypt"), ("words", "▤  Spectrum Words")]

    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("Waveforge · Audio Lab")
        self.geometry("1380x880")
        self.minsize(1180, 760)
        self.clip, self.original, self.undo_stack, self.busy = None, None, [], False
        self.q = queue.Queue()
        self._build()
        self.show("analyzer")
        self.refresh()
        self.after(60, self._poll)

    def _build(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._sidebar()
        self._topbar()
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=1, column=1, sticky="nsew", padx=22, pady=(4, 12))
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)
        self.transport = Transport(self, self)
        self.transport.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.pages = {"record": RecordPage(self.content, self), "analyzer": AnalyzerPage(self.content, self),
                      "manipulate": ManipulatePage(self.content, self), "voice": VoicePage(self.content, self),
                      "restore": RestorePage(self.content, self), "encrypt": EncryptPage(self.content, self), "decrypt": DecryptPage(self.content, self),
                      "words": WordsPage(self.content, self)}
        self.current = None

    def set_theme(self, name):
        if name == THEME_NAME:
            return
        if self.busy or self.pages["record"].stream is not None:
            return messagebox.showinfo("Waveforge", "Finish the current task or recording before changing the theme.")
        self.after(20, lambda: self._rebuild(name))  # let the clicked swatch finish before destroying it

    def _rebuild(self, name):
        current = self.current
        self.transport.stop()
        for w in self.winfo_children():
            w.destroy()
        apply_theme(name)
        save_theme(name)
        self.configure(fg_color=BG)
        self._build()
        self.show(current if current in self.pages else "analyzer")
        self.refresh()

    # layout ----------------------------------------------------------
    def _sidebar(self):
        sb = ctk.CTkFrame(self, fg_color=SIDEBAR, corner_radius=0, width=232)
        sb.grid(row=0, column=0, rowspan=2, sticky="nsw")
        sb.grid_propagate(False)
        logo = tk.Canvas(sb, width=46, height=34, bg=SIDEBAR, highlightthickness=0)
        for i, h in enumerate((10, 20, 30, 16, 26, 12)):
            logo.create_rectangle(2 + i * 7, 17 - h / 2, 7 + i * 7, 17 + h / 2, fill=ACCENT if i % 2 else CYAN, width=0)
        logo.pack(anchor="w", padx=22, pady=(26, 0))
        ctk.CTkLabel(sb, text="WAVEFORGE", font=font(20, "bold"), text_color=TEXT).pack(anchor="w", padx=22, pady=(6, 0))
        ctk.CTkLabel(sb, text="AUDIO LAB", font=font(10, "bold"), text_color=MUTED).pack(anchor="w", padx=22, pady=(0, 26))
        self.nav = {}
        for key, label in self.NAV:
            b = ctk.CTkButton(sb, text=label, anchor="w", height=42, corner_radius=10, fg_color="transparent",
                              hover_color=PANEL2, text_color=MUTED, font=font(14, "bold"), command=lambda k=key: self.show(k))
            b.pack(fill="x", padx=14, pady=2)
            self.nav[key] = b
        box = ctk.CTkFrame(sb, fg_color="transparent")
        box.pack(side="bottom", fill="x", padx=18, pady=(0, 18))
        ctk.CTkLabel(box, text=f"THEME  ·  {THEME_NAME.upper()}", font=font(10, "bold"), text_color=MUTED).pack(
            anchor="w", pady=(0, 8))
        row = ctk.CTkFrame(box, fg_color="transparent")
        row.pack(anchor="w")
        for name, pal in THEMES.items():
            on = name == THEME_NAME
            ctk.CTkButton(row, text="", width=24, height=24, corner_radius=12, fg_color=pal["ACCENT"],
                          hover_color=pal["ACCENT_H"], border_width=3, border_color=TEXT if on else pal["PANEL"],
                          command=lambda n=name: self.set_theme(n)).pack(side="left", padx=3)

    def _topbar(self):
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=0, column=1, sticky="ew", padx=22, pady=(20, 8))
        bar.grid_columnconfigure(0, weight=1)
        self.chip = ctk.CTkLabel(bar, text="No audio loaded", font=font(13, "bold"), text_color=MUTED, fg_color=PANEL,
                                 corner_radius=14, height=34, padx=16)
        self.chip.grid(row=0, column=0, sticky="w")
        button(bar, "Import", self.import_audio, width=96).grid(row=0, column=1, padx=4)
        button(bar, "Export", self.export_audio, "ghost", width=96).grid(row=0, column=2, padx=4)
        button(bar, "Undo", self.undo, "ghost", width=80).grid(row=0, column=3, padx=4)
        button(bar, "Reset", self.reset, "danger", width=80).grid(row=0, column=4, padx=(4, 0))

    def show(self, key, tab=None):
        if self.current:
            self.pages[self.current].grid_forget()
            self.nav[self.current].configure(fg_color="transparent", text_color=MUTED)
        self.current = key
        self.pages[key].grid(row=0, column=0, sticky="nsew")
        self.nav[key].configure(fg_color=PANEL2, text_color=TEXT)
        if tab:
            self.pages[key].select(tab)
        self.pages[key].on_show()

    # state -----------------------------------------------------------
    def status(self, text):
        self.transport.status.configure(text=text)

    def refresh(self):
        c = self.clip
        self.chip.configure(text="No audio loaded" if c is None else
                            f"{c.name}  ·  {fmt_time(c.duration)}  ·  {c.sr / 1000:.1f} kHz  ·  "
                            f"{'stereo' if c.data.shape[1] == 2 else 'mono'}" + (f"  ·  {c.note}" if c.note else ""),
                            text_color=MUTED if c is None else TEXT)
        self.transport.new_clip()
        for p in self.pages.values():
            p.on_clip()

    def push(self, clip):
        self.undo_stack.append(self.clip)
        del self.undo_stack[:-15]
        self.clip = clip
        self.refresh()

    def undo(self):
        if self.undo_stack and not self.busy:
            self.clip = self.undo_stack.pop()
            self.refresh()
            self.status("Undone")

    def reset(self):
        if self.original is not None and not self.busy:
            self.push(Clip(self.original.data, self.original.sr, self.original.name))
            self.status("Reset to original")

    # io --------------------------------------------------------------
    def import_audio(self):
        path = filedialog.askopenfilename(title="Import audio", filetypes=[
            ("Audio", "*.wav *.flac *.ogg *.mp3 *.aiff *.aif"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            if sf.info(path).subtype == "PCM_16":  # exact int16 path keeps encrypted audio lossless
                data, sr = sf.read(path, dtype="int16", always_2d=True)
                data = dsp.from_int16(data)
            else:
                data, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception as e:
            return messagebox.showerror("Waveforge", f"Could not open file:\n{e}")
        clip = Clip(np.ascontiguousarray(data[:, :2]), sr, os.path.basename(path))
        self.adopt(clip)
        self.status("Loaded")

    def adopt(self, clip):
        """Make `clip` the freshly loaded audio: it becomes the original and the undo history starts over."""
        self.original, self.undo_stack, self.clip = Clip(clip.data, clip.sr, clip.name), [], clip
        self.refresh()

    def export_audio(self):
        if self.clip is None:
            return messagebox.showinfo("Waveforge", "Nothing to export yet.")
        stem = os.path.splitext(self.clip.name)[0]
        note = (self.clip.note or "edit").replace(" ", "_")
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile=f"{stem}_{note}", filetypes=[
            ("WAV (lossless)", "*.wav"), ("FLAC (lossless)", "*.flac"), ("OGG Vorbis (lossy)", "*.ogg")])
        if not path:
            return
        try:
            if dsp.read_header(self.clip.data) is not None:  # encrypted: must stay lossless 32-bit float
                if not path.lower().endswith(".wav"):
                    path = os.path.splitext(path)[0] + ".wav"
                    messagebox.showinfo("Waveforge", "Encrypted audio is saved as a 32-bit float WAV so it stays decryptable.")
                sf.write(path, self.clip.data, self.clip.sr, subtype="FLOAT")
            elif path.lower().endswith(".ogg"):
                if "spectrum" in self.clip.note:
                    return messagebox.showwarning("Waveforge", "Lossy OGG would destroy the hidden spectrum text. Use WAV or FLAC.")
                sf.write(path, self.clip.data, self.clip.sr, format="OGG", subtype="VORBIS")
            else:
                sf.write(path, dsp.to_int16(self.clip.data), self.clip.sr, subtype="PCM_16")
            self.status("Exported")
        except Exception as e:
            messagebox.showerror("Waveforge", f"Export failed:\n{e}")

    # background work -------------------------------------------------
    def run(self, fn, done, label="Working…"):
        if self.busy:
            return
        self.busy = True
        self.status(label)
        self.transport.progress.grid(row=1, column=3, padx=(10, 20), pady=(0, 24), sticky="n")
        self.transport.status.grid_remove()
        self.transport.progress.start()

        def work():
            try:
                self.q.put((done, fn(), None))
            except Exception as e:  # noqa: BLE001
                self.q.put((done, None, e))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                done, res, err = self.q.get_nowait()
                self.busy = False
                self.transport.progress.stop()
                self.transport.progress.grid_remove()
                self.transport.status.grid()
                if err:
                    self.status("Failed")
                    messagebox.showerror("Waveforge", str(err))
                else:
                    done(res)
        except queue.Empty:
            pass
        self.after(60, self._poll)

    def apply(self, fn, note, label, base=None, after=None):
        src = base or self.clip
        if src is None:
            return messagebox.showinfo("Waveforge", "Import an audio file first.")

        def done(res):
            data, sr = res if isinstance(res, tuple) else (res, src.sr)
            self.push(Clip(np.ascontiguousarray(dsp.limit(data)), sr, src.name, note))
            if base is not None and self.original is None:
                self.original = Clip(self.clip.data, sr, src.name)
            self.status(f"Done · {note}")
            if after:
                after()

        self.run(lambda: fn(src.data, src.sr), done, label)


if __name__ == "__main__":
    App().mainloop()