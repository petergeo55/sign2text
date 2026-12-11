"""Live sign-to-text: hold a letter for ~1 s and it is added to the sentence.

Keys: SPACE = add a space, BACKSPACE = delete, C = clear, S = speak the text (Windows), ESC = quit.
"""
import subprocess
import sys
from collections import Counter, deque

import cv2
import torch

from hands import HandDetector, draw, normalize
from train import MODEL, SignNet

HOLD_FRAMES, MIN_CONF = 20, 0.8


def speak(text):
    if sys.platform == "win32" and text.strip():
        cmd = ("Add-Type -AssemblyName System.Speech; "
               "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:SIGN_TEXT)")
        subprocess.Popen(["powershell", "-NoProfile", "-Command", cmd],
                         env={**__import__("os").environ, "SIGN_TEXT": text})


def main():
    ckpt = torch.load(MODEL)
    labels = ckpt["labels"]
    model = SignNet(len(labels))
    model.load_state_dict(ckpt["state"])
    model.eval()

    det, cap = HandDetector(), cv2.VideoCapture(0)
    recent, text, last_added = deque(maxlen=HOLD_FRAMES), "", None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        pts = det.detect(frame)
        letter = None
        if pts is not None:
            draw(frame, pts)
            with torch.no_grad():
                probs = model(torch.tensor(normalize(pts))[None]).softmax(1)[0]
            conf, idx = probs.max(0)
            if conf >= MIN_CONF:
                letter = labels[idx]
                cv2.putText(frame, f"{letter} {conf:.0%}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
        recent.append(letter)
        top, n = Counter(recent).most_common(1)[0]
        if top and n == HOLD_FRAMES and top != last_added:
            text += top
            last_added = top
        if letter is None:
            last_added = None  # lowering the hand allows the same letter twice

        cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(frame, text[-35:] + "_", (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow("sign2text - ESC to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            text += " "
        elif key == 8:
            text = text[:-1]
        elif key in (ord("c"), ord("C")):
            text = ""
        elif key in (ord("s"), ord("S")):
            speak(text)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
