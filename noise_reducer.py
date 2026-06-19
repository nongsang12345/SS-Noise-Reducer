#!/usr/bin/env python3
"""ตัด/ลดเสียง noise จากไฟล์ WAV และ MP3"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfilt

SUPPORTED_INPUT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
OUTPUT_SUFFIX = "_cleaned"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = librosa.load(str(path), sr=None, mono=False)
    if audio.ndim == 1:
        return audio, sr
    return audio.T, sr


def reduce_noise(
    audio: np.ndarray,
    sample_rate: int,
    *,
    noise_clip: np.ndarray | None = None,
    stationary: bool = True,
    prop_decrease: float = 0.8,
) -> np.ndarray:
    if audio.ndim == 1:
        return nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            y_noise=noise_clip,
            stationary=stationary,
            prop_decrease=prop_decrease,
        )

    channels = []
    for ch in range(audio.shape[1]):
        noise_ch = noise_clip[:, ch] if noise_clip is not None else None
        channels.append(
            nr.reduce_noise(
                y=audio[:, ch],
                sr=sample_rate,
                y_noise=noise_ch,
                stationary=stationary,
                prop_decrease=prop_decrease,
            )
        )
    return np.column_stack(channels)


def deess(
    audio: np.ndarray,
    sample_rate: int,
    *,
    amount: float = 0.55,
    detect_low_hz: float = 4000.0,
    detect_high_hz: float = 9000.0,
    split_hz: float = 3500.0,
) -> np.ndarray:
    """ลดเสียง ส/ซ ที่แหลมและซ่า (de-essing)"""

    def process_mono(y: np.ndarray) -> np.ndarray:
        sos_detect = butter(
            4, [detect_low_hz, detect_high_hz], btype="band", fs=sample_rate, output="sos"
        )
        sib = sosfilt(sos_detect, y)
        envelope = np.abs(hilbert(sib))
        smooth_size = max(1, int(sample_rate * 0.005))
        envelope = uniform_filter1d(envelope, size=smooth_size)

        thresh = np.percentile(envelope, 82)
        if thresh < 1e-8:
            return y

        over = np.clip((envelope - thresh) / (thresh + 1e-8), 0.0, 1.0)
        gain = 1.0 - amount * over

        sos_high = butter(2, split_hz, btype="high", fs=sample_rate, output="sos")
        high = sosfilt(sos_high, y)
        low = y - high
        return low + high * gain

    if audio.ndim == 1:
        return process_mono(audio)

    channels = [process_mono(audio[:, ch]) for ch in range(audio.shape[1])]
    return np.column_stack(channels)


def save_audio(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()

    if ext == ".mp3":
        if shutil.which("ffmpeg") is None:
            wav_path = path.with_suffix(".wav")
            sf.write(str(wav_path), audio, sample_rate)
            print(
                f"ไม่พบ ffmpeg — บันทึกเป็น WAV แทน: {wav_path}\n"
                "ติดตั้ง ffmpeg แล้วลอง export เป็น MP3 อีกครั้ง"
            )
            return wav_path

        from pydub import AudioSegment

        tmp_wav = path.with_suffix(".tmp.wav")
        sf.write(str(tmp_wav), audio, sample_rate)
        try:
            segment = AudioSegment.from_wav(str(tmp_wav))
            segment.export(str(path), format="mp3", bitrate="192k")
        finally:
            tmp_wav.unlink(missing_ok=True)
        return path

    sf.write(str(path), audio, sample_rate)
    return path


def make_output_path(
    input_path: Path,
    output_dir: Path | None = None,
    *,
    output_ext: str | None = None,
) -> Path:
    directory = output_dir or DEFAULT_OUTPUT_DIR
    directory.mkdir(parents=True, exist_ok=True)

    ext = output_ext or input_path.suffix
    if not ext.startswith("."):
        ext = f".{ext}"

    base_name = f"{input_path.stem}{OUTPUT_SUFFIX}{ext}"
    candidate = directory / base_name
    if not candidate.exists():
        return candidate

    counter = 2
    while True:
        candidate = directory / f"{input_path.stem}{OUTPUT_SUFFIX}_{counter}{ext}"
        if not candidate.exists():
            return candidate
        counter += 1


def resolve_batch_output_dir(output: Path | None, input_paths: list[Path]) -> Path:
    if output is None:
        return DEFAULT_OUTPUT_DIR
    if output.is_dir() or not output.suffix:
        return output
    if len(input_paths) == 1:
        return output.parent
    return output.parent


def process_file(
    input_path: Path,
    output_path: Path | None = None,
    *,
    noise_seconds: float = 0.5,
    noise_file: Path | None = None,
    stationary: bool = True,
    prop_decrease: float = 0.8,
    deess_amount: float = 0.55,
    skip_deess: bool = False,
) -> Path:
    input_path = input_path.resolve()
    if input_path.suffix.lower() not in SUPPORTED_INPUT:
        raise ValueError(f"รองรับเฉพาะ: {', '.join(sorted(SUPPORTED_INPUT))}")

    if not input_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์: {input_path}")

    print(f"กำลังโหลด: {input_path.name}")
    audio, sr = load_audio(input_path)

    noise_clip = None
    if noise_file is not None:
        noise_audio, noise_sr = load_audio(noise_file.resolve())
        if noise_sr != sr:
            if noise_audio.ndim == 1:
                noise_audio = librosa.resample(noise_audio, orig_sr=noise_sr, target_sr=sr)
            else:
                noise_audio = np.column_stack(
                    [
                        librosa.resample(noise_audio[:, i], orig_sr=noise_sr, target_sr=sr)
                        for i in range(noise_audio.shape[1])
                    ]
                )
        noise_clip = noise_audio
        print(f"ใช้ noise profile จาก: {noise_file.name}")
    elif noise_seconds > 0:
        n_samples = int(noise_seconds * sr)
        if audio.ndim == 1:
            noise_clip = audio[:n_samples]
        else:
            noise_clip = audio[:n_samples, :]
        print(f"ใช้ {noise_seconds:.1f} วินาทีแรกเป็น noise profile")

    print("กำลังลด noise...")
    cleaned = reduce_noise(
        audio,
        sr,
        noise_clip=noise_clip,
        stationary=stationary,
        prop_decrease=prop_decrease,
    )

    if not skip_deess and deess_amount > 0:
        print("กำลังลดเสียง ส/ซ ที่ซ่า...")
        cleaned = deess(cleaned, sr, amount=deess_amount)

    out = output_path or make_output_path(input_path, DEFAULT_OUTPUT_DIR)
    saved = save_audio(out.resolve(), cleaned, sr)
    print(f"เสร็จแล้ว: {saved}")
    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ตัด/ลดเสียง noise จากไฟล์ WAV และ MP3",
    )
    parser.add_argument("input", nargs="+", help="ไฟล์เสียง หรือโฟลเดอร์")
    parser.add_argument("-o", "--output", help="ไฟล์หรือโฟลเดอร์ปลายทาง")
    parser.add_argument(
        "--noise-seconds",
        type=float,
        default=0.5,
        help="ใช้วินาทีแรกของไฟล์เป็น noise profile (ค่าเริ่มต้น 0.5, ใส่ 0 เพื่อปิด)",
    )
    parser.add_argument(
        "--noise-file",
        type=Path,
        help="ไฟล์ที่มีเฉพาะเสียง noise สำหรับ profile",
    )
    parser.add_argument(
        "--non-stationary",
        action="store_true",
        help="ใช้โหมด non-stationary (เหมาะกับ noise ที่เปลี่ยนไปตามเวลา)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.8,
        help="ความแรงในการลด noise 0.0–1.0 (ค่าเริ่มต้น 0.8)",
    )
    parser.add_argument(
        "--deess",
        type=float,
        default=0.55,
        help="ความแรงลดเสียง ส/ซ 0.0–1.0 (ค่าเริ่มต้น 0.55, ใส่ 0 เพื่อปิด)",
    )
    parser.add_argument("--no-deess", action="store_true", help="ปิดการลดเสียง ส/ซ")
    parser.add_argument("--gui", action="store_true", help="เปิดหน้าต่าง GUI")
    return parser


def collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for ext in SUPPORTED_INPUT:
                files.extend(sorted(path.glob(f"*{ext}")))
                files.extend(sorted(path.glob(f"*{ext.upper()}")))
        elif path.is_file():
            files.append(path)
        else:
            print(f"ข้าม (ไม่พบ): {path}", file=sys.stderr)
    return files


def run_cli(args: argparse.Namespace) -> int:
    inputs = collect_inputs(args.input)
    if not inputs:
        print("ไม่พบไฟล์เสียงที่รองรับ", file=sys.stderr)
        return 1

    output = Path(args.output) if args.output else None
    output_dir = resolve_batch_output_dir(output, inputs)
    errors = 0

    for i, input_path in enumerate(inputs):
        if output and len(inputs) == 1 and output.suffix:
            out_path = output
        else:
            out_path = make_output_path(input_path, output_dir)

        try:
            process_file(
                input_path,
                out_path,
                noise_seconds=args.noise_seconds,
                noise_file=args.noise_file,
                stationary=not args.non_stationary,
                prop_decrease=args.strength,
                deess_amount=0.0 if args.no_deess else args.deess,
                skip_deess=args.no_deess,
            )
        except Exception as exc:
            print(f"ผิดพลาด ({input_path.name}): {exc}", file=sys.stderr)
            errors += 1

        if len(inputs) > 1:
            print(f"[{i + 1}/{len(inputs)}]")

    return 1 if errors else 0


def run_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Noise Reducer — ตัดเสียง Noise + ลดเสียง ส/ซ")
    root.geometry("560x520")
    root.minsize(560, 520)

    selected_files: list[Path] = []
    output_dir_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
    noise_sec_var = tk.DoubleVar(value=0.5)
    strength_var = tk.DoubleVar(value=0.8)
    deess_var = tk.DoubleVar(value=0.55)
    mode_var = tk.StringVar(value="stationary")
    status_var = tk.StringVar(value="เพิ่มไฟล์แล้วกด ประมวลผล")

    def refresh_file_list() -> None:
        file_list.delete(0, tk.END)
        for path in selected_files:
            file_list.insert(tk.END, path.name)
        count_var.set(f"{len(selected_files)} ไฟล์")
        if selected_files:
            preview = make_output_path(selected_files[0], Path(output_dir_var.get()))
            preview_var.set(f"ตัวอย่างชื่อ: {preview.name}")

    def add_files():
        paths = filedialog.askopenfilenames(
            title="เลือกไฟล์เสียง (เลือกได้หลายไฟล์)",
            filetypes=[
                ("Audio", "*.wav *.mp3 *.flac *.ogg *.m4a"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        existing = {p.resolve() for p in selected_files}
        for raw in paths:
            path = Path(raw).resolve()
            if path not in existing:
                selected_files.append(path)
                existing.add(path)
        refresh_file_list()

    def remove_selected():
        indices = list(file_list.curselection())
        if not indices:
            return
        for idx in reversed(indices):
            del selected_files[idx]
        refresh_file_list()

    def clear_files():
        selected_files.clear()
        refresh_file_list()

    def browse_output_dir():
        path = filedialog.askdirectory(
            title="เลือกโฟลเดอร์บันทึกผลลัพธ์",
            initialdir=output_dir_var.get() or str(DEFAULT_OUTPUT_DIR),
        )
        if path:
            output_dir_var.set(path)
            refresh_file_list()

    def on_process():
        if not selected_files:
            messagebox.showwarning("แจ้งเตือน", "กรุณาเพิ่มไฟล์เสียงอย่างน้อย 1 ไฟล์")
            return

        output_dir = Path(output_dir_var.get().strip() or DEFAULT_OUTPUT_DIR)
        btn_process.config(state=tk.DISABLED)
        progress.start(10)
        saved_files: list[Path] = []
        errors: list[str] = []

        try:
            for index, path in enumerate(selected_files, start=1):
                status_var.set(f"กำลังประมวลผล {index}/{len(selected_files)}: {path.name}")
                root.update_idletasks()
                out_path = make_output_path(path, output_dir)
                try:
                    saved = process_file(
                        path,
                        out_path,
                        noise_seconds=noise_sec_var.get(),
                        stationary=mode_var.get() == "stationary",
                        prop_decrease=strength_var.get(),
                        deess_amount=deess_var.get(),
                    )
                    saved_files.append(saved)
                except Exception as exc:
                    errors.append(f"{path.name}: {exc}")

            if errors:
                status_var.set(f"เสร็จบางส่วน ({len(saved_files)}/{len(selected_files)})")
                messagebox.showwarning(
                    "เสร็จบางส่วน",
                    "สำเร็จ:\n"
                    + "\n".join(p.name for p in saved_files)
                    + "\n\nผิดพลาด:\n"
                    + "\n".join(errors),
                )
            else:
                status_var.set(f"เสร็จสิ้น {len(saved_files)} ไฟล์ → {output_dir}")
                messagebox.showinfo(
                    "สำเร็จ",
                    f"ประมวลผล {len(saved_files)} ไฟล์แล้ว\n\n"
                    f"บันทึกที่:\n{output_dir}\n\n"
                    f"ชื่อไฟล์: ชื่อเดิม{OUTPUT_SUFFIX}.wav",
                )
        finally:
            progress.stop()
            btn_process.config(state=tk.NORMAL)

    pad = {"padx": 12, "pady": 4}
    frame = ttk.Frame(root, padding=12)
    frame.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frame, text="ไฟล์เสียง (เลือกได้หลายไฟล์):").grid(row=0, column=0, sticky="w")
    list_frame = ttk.Frame(frame)
    list_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 4))
    file_list = tk.Listbox(list_frame, height=6, selectmode=tk.EXTENDED, width=58)
    file_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=file_list.yview)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    file_list.config(yscrollcommand=scroll.set)

    btn_row = ttk.Frame(frame)
    btn_row.grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 8))
    ttk.Button(btn_row, text="เพิ่มไฟล์...", command=add_files).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(btn_row, text="ลบที่เลือก", command=remove_selected).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(btn_row, text="ล้างทั้งหมด", command=clear_files).pack(side=tk.LEFT)
    count_var = tk.StringVar(value="0 ไฟล์")
    ttk.Label(btn_row, textvariable=count_var).pack(side=tk.LEFT, padx=(12, 0))

    ttk.Label(frame, text="โฟลเดอร์บันทึกผลลัพธ์:").grid(row=3, column=0, sticky="w")
    ttk.Entry(frame, textvariable=output_dir_var, width=42).grid(row=4, column=0, sticky="ew")
    ttk.Button(frame, text="เลือก...", command=browse_output_dir).grid(row=4, column=1, **pad)
    preview_var = tk.StringVar(value=f"ตัวอย่างชื่อ: voice{OUTPUT_SUFFIX}.wav")
    ttk.Label(frame, textvariable=preview_var, foreground="#555").grid(
        row=5, column=0, columnspan=2, sticky="w"
    )

    ttk.Label(frame, text="วินาทีแรกเป็น noise profile:").grid(row=6, column=0, sticky="w")
    ttk.Spinbox(frame, from_=0, to=10, increment=0.1, textvariable=noise_sec_var, width=8).grid(
        row=7, column=0, sticky="w"
    )

    ttk.Label(frame, text="ความแรงลด noise (0–1):").grid(row=8, column=0, sticky="w")
    ttk.Scale(frame, from_=0.1, to=1.0, variable=strength_var, orient=tk.HORIZONTAL).grid(
        row=9, column=0, columnspan=2, sticky="ew"
    )

    ttk.Label(frame, text="ความแรงลดเสียง ส/ซ (0–1):").grid(row=10, column=0, sticky="w")
    ttk.Scale(frame, from_=0.0, to=1.0, variable=deess_var, orient=tk.HORIZONTAL).grid(
        row=11, column=0, columnspan=2, sticky="ew"
    )

    ttk.Label(frame, text="โหมด noise:").grid(row=12, column=0, sticky="w")
    mode_frame = ttk.Frame(frame)
    mode_frame.grid(row=13, column=0, columnspan=2, sticky="w")
    ttk.Radiobutton(
        mode_frame, text="คงที่ (พัดลม/ฮัม)", variable=mode_var, value="stationary"
    ).pack(side=tk.LEFT, padx=(0, 12))
    ttk.Radiobutton(
        mode_frame, text="เปลี่ยนตามเวลา", variable=mode_var, value="non-stationary"
    ).pack(side=tk.LEFT)

    btn_process = ttk.Button(frame, text="ประมวลผลทั้งหมด", command=on_process)
    btn_process.grid(row=14, column=0, columnspan=2, pady=12)

    progress = ttk.Progressbar(frame, mode="indeterminate")
    progress.grid(row=15, column=0, columnspan=2, sticky="ew")

    ttk.Label(frame, textvariable=status_var).grid(row=16, column=0, columnspan=2, sticky="w")

    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(1, weight=1)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    root.mainloop()


def main() -> int:
    parser = build_parser()
    if len(sys.argv) == 1:
        run_gui()
        return 0

    args = parser.parse_args()
    if args.gui:
        run_gui()
        return 0
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
