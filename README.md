# sign2text: Sign-Language Alphabet to Text

Real-time webcam app that reads American Sign Language (ASL) letters and types them as text, with optional speech output.

## How it works

1. **Hand landmarks:** MediaPipe Hand Landmarker finds 21 points on the hand in each frame.
2. **Normalisation:** points are moved so the wrist is at the origin, scaled by palm size, and left hands are mirrored to right. So the model learns the *shape* of the sign, not where the hand is or how far it is from the camera.
3. **Classifier:** a small PyTorch network (63 -> 128 -> 64 -> letters) trained on my own recorded data, with noise and scale augmentation.
4. **Text:** holding a letter steadily for ~20 frames adds it to the sentence; `S` reads the sentence aloud.

## Results

_To be filled after training on recorded data (see `results.json`)._

## Run

```bash
pip install -r requirements.txt
python collect.py   # press a letter key to start/stop recording that sign
python train.py     # trains, prints test accuracy, writes results.json
python live.py      # SPACE = space, BACKSPACE = delete, C = clear, S = speak, ESC = quit
```

Static letters only: J and Z need motion and are not included.
