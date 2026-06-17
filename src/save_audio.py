import os
import shutil

import librosa
import soundfile as sf

from config import *
from methods import *


def save_processed_audio():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    for filename in os.listdir(PROCESSED_DIR):
        path = os.path.join(PROCESSED_DIR, filename)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    speakers = sorted(os.listdir(ORIGINAL_DIR))

    for spk in speakers:
        spk_in = os.path.join(ORIGINAL_DIR, spk)

        if not os.path.isdir(spk_in):
            continue

        for p in PARAMS_PITCH:
            os.makedirs(os.path.join(PROCESSED_DIR, f"pitch_{p}", spk), exist_ok=True)

        for p in PARAMS_NOISE:
            os.makedirs(os.path.join(PROCESSED_DIR, f"noise_{p}", spk), exist_ok=True)

        for p in PARAMS_TEMPO:
            os.makedirs(os.path.join(PROCESSED_DIR, f"tempo_{p}", spk), exist_ok=True)

        for p in PARAMS_FORMANT:
            os.makedirs(os.path.join(PROCESSED_DIR, f"formant_{p}", spk), exist_ok=True)

        for p in PARAMS_WARP:
            os.makedirs(os.path.join(PROCESSED_DIR, f"warp_{p}", spk), exist_ok=True)

        for p in PARAMS_COMBINED:
            os.makedirs(os.path.join(PROCESSED_DIR, f"pitch_{p[0]}_formant_{p[1]}", spk), exist_ok=True)

        files = sorted([f for f in os.listdir(spk_in) if f.endswith(".wav")])

        print(f"\nMówca {spk} ({len(files)} plików)")

        for i, file in enumerate(files, start=1):
            in_path = os.path.join(spk_in, file)

            y = librosa.load(in_path, sr=SR, mono=True)[0]

            for p in PARAMS_PITCH:
                y_pitch = pitch_shift(y, SR, n_steps=p)
                sf.write(os.path.join(PROCESSED_DIR, f"pitch_{p}", spk, file), y_pitch, SR)

            for p in PARAMS_NOISE:
                y_noise = add_noise(y, p)
                sf.write(os.path.join(PROCESSED_DIR, f"noise_{p}", spk, file), y_noise, SR)

            for p in PARAMS_TEMPO:
                y_tempo = change_tempo(y, p)
                sf.write(os.path.join(PROCESSED_DIR, f"tempo_{p}", spk, file), y_tempo, SR)

            for p in PARAMS_WARP:
                y_warp = warp(y, p)
                sf.write(os.path.join(PROCESSED_DIR, f"warp_{p}", spk, file), y_warp, SR)

            for p in PARAMS_FORMANT:
                y_fshift = formant_shift(in_path, factor=p)
                sf.write(os.path.join(PROCESSED_DIR, f"formant_{p}", spk, file), y_fshift, SR)

            for p in PARAMS_COMBINED:
                y_pitch = pitch_shift(y, SR, n_steps=p[0])
                y_pitch_fshift = formant_shift(y_pitch, factor=p[1])
                sf.write(os.path.join(PROCESSED_DIR, f"pitch_{p[0]}_formant_{p[1]}", spk, file), y_pitch_fshift, SR)

            print(f"Przetworzono {file}")


save_processed_audio()