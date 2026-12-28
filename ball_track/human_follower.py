#!/usr/bin/env python3
"""
Human follower for the SunFounder PiCar-V (adapted from ball_tracker.py).

The camera pan/tilt servos track a person detected with OpenCV's built-in HOG
people detector (no model download needed). The car drives toward the person
and stops when they are close enough or lost.

Run on the Pi:   python3 human_follower.py
Test detection:  python3 human_follower.py --image photo.jpg   (no hardware needed)

SAFETY: speed is kept low by default. Test with the wheels off the ground
first (set REAR_WHEELS_ENABLE = False to test steering/camera only).
"""
import os
import sys
import time

import cv2
import numpy as np

# ----------------------------------------------------------------- settings
SHOW_IMAGE_ENABLE   = False   # needs a DISPLAY, slows tracking
REAR_WHEELS_ENABLE  = True
FRONT_WHEELS_ENABLE = True
PAN_TILT_ENABLE     = True

SCREEN_WIDTH  = 320           # HOG needs a bit more resolution than the ball tracker
SCREEN_HEIGHT = 240
CENTER_X = SCREEN_WIDTH / 2
CENTER_Y = SCREEN_HEIGHT / 2

# Person box height as a fraction of the frame height ~ distance.
TOO_FAR_FRACTION   = 0.45     # smaller than this -> drive forward
TOO_CLOSE_FRACTION = 0.80     # bigger than this  -> stop
MIN_FRACTION       = 0.20     # ignore detections smaller than this (noise)

MOTOR_SPEED = 35              # low on purpose; raise gradually (0-100)
LOST_FRAMES_STOP = 3          # stop after this many frames without a person
DETECT_EVERY = 1              # run HOG every N frames (raise on slow Pis)

CAMERA_X_ANGLE = 20           # same meaning as in ball_tracker.py
CAMERA_Y_ANGLE = 20
MIDDLE_TOLERANT = 10
PAN_ANGLE_MAX, PAN_ANGLE_MIN = 170, 10
TILT_ANGLE_MAX, TILT_ANGLE_MIN = 150, 70
FW_ANGLE_MAX, FW_ANGLE_MIN = 90 + 30, 90 - 30
SMOOTHING = 0.6               # 0 = no smoothing, closer to 1 = smoother/slower

# ---------------------------------------------------------------- detection
_hog = cv2.HOGDescriptor()
_hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def find_person(frame):
    """Return ((cx, cy), height_fraction, box) for the biggest person, or
    ((0, 0), 0, None) if nobody is found. Coordinates are in `frame` pixels."""
    h, w = frame.shape[:2]
    rects, weights = _hog.detectMultiScale(
        frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
    best, best_score = None, 0
    for (x, y, bw_, bh), wt in zip(rects, np.ravel(weights)):
        if wt < 0.3 or bh / float(h) < MIN_FRACTION:
            continue
        score = bh * wt
        if score > best_score:
            best, best_score = (x, y, bw_, bh), score
    if best is None:
        return (0, 0), 0, None
    x, y, bw_, bh = best
    # aim at the upper body (chest) rather than the box centre
    return (x + bw_ // 2, y + bh // 3), bh / float(h), best


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ------------------------------------------------------------------ control
def main():
    from picar import front_wheels, back_wheels
    from picar.SunFounder_PCA9685 import Servo
    import picar

    picar.setup()
    bw = back_wheels.Back_Wheels()
    fw = front_wheels.Front_Wheels()
    pan_servo = Servo.Servo(1)
    tilt_servo = Servo.Servo(2)
    picar.setup()
    fw.offset = 0
    pan_servo.offset = 10
    tilt_servo.offset = 0
    bw.speed = 0
    fw.turn(90)
    pan_servo.write(90)
    tilt_servo.write(90)

    cam = cv2.VideoCapture(-1)
    cam.set(3, SCREEN_WIDTH)
    cam.set(4, SCREEN_HEIGHT)
    if not cam.isOpened():
        print("Camera not open")
        return

    pan_angle, tilt_angle = 90.0, 90.0
    lost = 0
    frame_no = 0
    last = ((0, 0), 0, None)
    print("Begin! Ctrl+C to stop.")
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Failed to read image")
                bw.stop()
                time.sleep(0.1)
                continue
            if frame_no % DETECT_EVERY == 0:
                last = find_person(frame)
            frame_no += 1
            (x, y), frac, box = last

            if box is None:
                lost += 1
                if lost >= LOST_FRAMES_STOP:
                    bw.stop()
                continue
            lost = 0

            # camera tracking (proportional, smoothed)
            if abs(x - CENTER_X) > MIDDLE_TOLERANT:
                d = CAMERA_X_ANGLE / float(SCREEN_WIDTH) * (CENTER_X - x)
                pan_angle += (1 - SMOOTHING) * d
            if abs(y - CENTER_Y) > MIDDLE_TOLERANT:
                d = CAMERA_Y_ANGLE / float(SCREEN_HEIGHT) * (CENTER_Y - y)
                tilt_angle += (1 - SMOOTHING) * d
            pan_angle = _clamp(pan_angle, PAN_ANGLE_MIN, PAN_ANGLE_MAX)
            tilt_angle = _clamp(tilt_angle, TILT_ANGLE_MIN, TILT_ANGLE_MAX)
            if PAN_TILT_ENABLE:
                pan_servo.write(int(pan_angle))
                tilt_servo.write(int(tilt_angle))

            # steering follows the camera direction (same mapping as ball tracker)
            fw_angle = _clamp(180 - pan_angle, FW_ANGLE_MIN, FW_ANGLE_MAX)
            if FRONT_WHEELS_ENABLE:
                fw.turn(int(fw_angle))

            # distance: drive only if the person is far, stop if close
            if frac >= TOO_CLOSE_FRACTION or frac >= TOO_FAR_FRACTION:
                bw.stop()
            elif REAR_WHEELS_ENABLE:
                bw.speed = MOTOR_SPEED
                bw.forward()

            if SHOW_IMAGE_ENABLE and "DISPLAY" in os.environ:
                bx, by, bw_, bh = box
                cv2.rectangle(frame, (bx, by), (bx + bw_, by + bh), (0, 255, 0), 2)
                cv2.imshow("human follower", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        bw.stop()
        fw.turn(90)
        cam.release()


def test_image(path):
    img = cv2.imread(path)
    if img is None:
        print("cannot read", path)
        return 1
    scale = SCREEN_WIDTH / float(img.shape[1])
    img = cv2.resize(img, None, fx=scale, fy=scale)
    (x, y), frac, box = find_person(img)
    print("person:", box is not None, "center:", (x, y), "height_fraction: %.2f" % frac)
    if box is not None:
        bx, by, bw_, bh = box
        cv2.rectangle(img, (bx, by), (bx + bw_, by + bh), (0, 255, 0), 2)
        out = os.path.splitext(path)[0] + "_out.jpg"
        cv2.imwrite(out, img)
        print("saved", out)
    return 0 if box is not None else 2


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--image":
        sys.exit(test_image(sys.argv[2]))
    main()
