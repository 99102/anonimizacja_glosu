import os
import librosa

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import *
from methods import *


model = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', C=1, gamma='scale')
)

def extract_mfcc(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.std(delta, axis=1),
        np.mean(delta2, axis=1),
        np.std(delta2, axis=1)
    ])

    return features


def load_original():
    audio_list = []
    y = []

    speakers = sorted(os.listdir(ORIGINAL_DIR))

    for spk in speakers:
        spk_path = os.path.join(ORIGINAL_DIR, spk)

        if not os.path.isdir(spk_path):
            continue

        files = sorted([
            f for f in os.listdir(spk_path)
            if f.endswith(".wav")
        ])

        for file in files:
            file_path = os.path.join(spk_path, file)

            audio = librosa.load(file_path, sr=SR, mono=True)[0]

            audio_list.append(audio)
            y.append(spk)

    return audio_list, np.array(y)

def mfcc_arr_from_audio_list(audio_list):
    return np.array([extract_mfcc(audio) for audio in audio_list])

audio_list, y = load_original()

audio_train, audio_test, y_train, y_test = train_test_split(
    audio_list, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = mfcc_arr_from_audio_list(audio_train)

model.fit(X_train, y_train)

X_test = mfcc_arr_from_audio_list(audio_test)

acc = model.score(X_test, y_test)

results = {}

results["original"] = acc

for p in PARAMS_PITCH:
    audio_changed = [pitch_shift(audio, SR, n_steps=p) for audio in audio_test]
    X_test = mfcc_arr_from_audio_list(audio_changed)
    acc = model.score(X_test, y_test)
    results[f"pitch_{p}"] = acc

for p in PARAMS_NOISE:
    audio_changed = [add_noise(audio, sigma=p) for audio in audio_test]
    X_test = mfcc_arr_from_audio_list(audio_changed)
    acc = model.score(X_test, y_test)
    results[f"noise_{p}"] = acc

for p in PARAMS_TEMPO:
    audio_changed = [change_tempo(audio, rate=p) for audio in audio_test]
    X_test = mfcc_arr_from_audio_list(audio_changed)
    acc = model.score(X_test, y_test)
    results[f"tempo_{p}"] = acc

for p in PARAMS_WARP:
    audio_changed = [warp(audio, p=p) for audio in audio_test]
    X_test = mfcc_arr_from_audio_list(audio_changed)
    acc = model.score(X_test, y_test)
    results[f"warp_{p}"] = acc

for p in PARAMS_FORMANT:
    audio_changed = [formant_shift(audio, factor=p) for audio in audio_test]
    X_test = mfcc_arr_from_audio_list(audio_changed)
    acc = model.score(X_test, y_test)
    results[f"formant_{p}"] = acc

for p in PARAMS_COMBINED:
    audio_changed_p = [pitch_shift(audio, SR, n_steps=p[0]) for audio in audio_test]
    audio_changed_pf = [formant_shift(audio, factor=p[1]) for audio in audio_changed_p]
    X_test = mfcc_arr_from_audio_list(audio_changed_pf)
    acc = model.score(X_test, y_test)
    results[f"pitch_{p[0]}_formant_{p[1]}"] = acc

for method, acc in results.items():
    print(f"{method} -> {(acc*100.0):.2f}%")