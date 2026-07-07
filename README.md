# Music Generator

LSTM-based music generation model trained on MIDI files, producing new piano compositions.

## Credits
Base implementation adapted from [DataFlair's Music Generation tutorial](https://data-flair.training/blogs/music-generation-lstm/). The core architecture (stacked LSTM, note/chord encoding scheme) follows that tutorial; this repo adapts it to a specific dataset.

## Dataset
MIDI files sourced from classical piano compositions (Beethoven, Borodin, Brahms, Burgmüller, and others), located in `All Midi Files/`.

**Known limitation:** the training script (`auto_music_gen.py`) currently only processes the `schubert` subfolder (see the `file_path` variable). Other composer folders are present in the dataset but not yet wired into training. Either fix this before calling the project "trained on multiple composers," or scope the README claim down to match what the code does.

## Requirements
```
music21
tensorflow
numpy
scikit-learn
tqdm
```
Note: an earlier install attempt threw a pip hash mismatch on `mdurl`. If you hit this, don't just retry — check whether `requirements.txt` has stale/incorrect hashes, or whether the download was corrupted, before trusting the environment.

## How it works
1. Parses MIDI files, extracts piano note/chord sequences using `music21`
2. Filters out notes below a frequency threshold
3. Trains a 2-layer stacked LSTM (256 units each) to predict the next note given a 50-note sequence window
4. Generates new sequences via iterative prediction, exports to `pred_music.mid`

## Usage
```bash
python auto_music_gen.py
```
Output: `pred_music.mid`

## Known issues
- Training limited to one composer's folder despite a larger dataset being present
- No validation that generated output is musically coherent beyond loss/accuracy metrics
- Pip installs may fail on hash mismatches — verify `requirements.txt` before assuming it's clean
