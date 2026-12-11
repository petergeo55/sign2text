"""Record hand-landmark samples from the webcam.

Hold a sign in front of the camera, press its letter key to start recording,
press the same key again to stop. Each frame with a hand adds one row to data/samples.csv.
ESC quits. J and Z need motion, so they are not in the default set.
"""
import csv
import string

import cv2

from hands import ROOT, HandDetector, draw, normalize

LETTERS = [c for c in string.ascii_uppercase if c not in "JZ"]
CSV = ROOT / "data" / "samples.csv"


def counts():
    c = {k: 0 for k in LETTERS}
    if CSV.exists():
        with open(CSV, newline="") as f:
            for row in csv.reader(f):
                if row and row[0] in c:
                    c[row[0]] += 1
    return c


def main():
    CSV.parent.mkdir(exist_ok=True)
    det, cap = HandDetector(), cv2.VideoCapture(0)
    n, recording = counts(), None
    with open(CSV, "a", newline="") as f:
        writer = csv.writer(f)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            pts = det.detect(frame)
            if pts is not None:
                draw(frame, pts)
                if recording:
                    writer.writerow([recording, *normalize(pts).round(5)])
                    n[recording] += 1
            status = f"REC {recording}: {n[recording]}" if recording else "press a letter to record"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255) if recording else (255, 255, 255), 2)
            todo = " ".join(k for k in LETTERS if n[k] < 200)
            cv2.putText(frame, f"<200: {todo}", (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.imshow("collect - ESC to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            ch = chr(key).upper() if 32 < key < 127 else ""
            if ch in LETTERS:
                recording = None if recording == ch else ch
    cap.release()
    cv2.destroyAllWindows()
    print({k: v for k, v in n.items()})


if __name__ == "__main__":
    main()
