# Voice Signal Energy Classifier

Simple Python project for recording speech audio and classifying voice type with a basic energy-based method after FFT-domain filtering.

## Project Structure

```text
voice-signal-energy-classifier/
├── project.py
├── convert.py
├── requirements.txt
├── .gitignore
└── samples/
    ├── male.wav
    └── female.wav
```

`project.py` reads only from the local `samples/` folder inside this repository.

## Setup

```bash
cd voice-signal-energy-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run classifier and plots:

```bash
python project.py
```

Run microphone recorder:

```bash
python convert.py
```

Recorder inputs:
- output filename (recommended: `samples/new_voice.wav`)
- recording duration in seconds

## How Classification Works

1. Load reference samples (`samples/male.wav` and `samples/female.wav`).
2. Apply frequency-domain filtering (50-5000 Hz).
3. Compute signal energy for filtered signals.
4. Classify a test sample by nearest energy distance.

## Notes

- Current test sample in `project.py` is `samples/female.wav`.
- To test another recording, change `new_file_path` in `project.py`.
