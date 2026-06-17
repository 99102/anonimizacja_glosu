import os

from config import ORIGINAL_DIR


def rename_files():
    speakers = sorted(os.listdir(ORIGINAL_DIR))

    for speaker in speakers:
        speaker_path = os.path.join(ORIGINAL_DIR, speaker)

        if not os.path.isdir(speaker_path):
            continue

        files = sorted([
            f for f in os.listdir(speaker_path)
            if f.endswith(".wav")
        ])

        print(f"\nMówca {speaker} ({len(files)} plików)")

        for i, filename in enumerate(files, start=1):
            old_path = os.path.join(speaker_path, filename)

            new_name = f"{speaker}_{i:03d}.wav"
            new_path = os.path.join(speaker_path, new_name)

            os.rename(old_path, new_path)

            print(f"{filename}  ->  {new_name}")


rename_files()