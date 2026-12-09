"""Real-time DKS with a webcam (or a video file) and MediaPipe Pose.

1. Stand so that the whole body is visible (frontal view for abduction exercises, side view for squat and lunge).
2. Perform three correct repetitions under supervision: they calibrate your personal reference.
3. Every later repetition is scored on screen with its weakest component as feedback.

Usage:
  python realtime_demo.py --exercise r_squat --model pose_landmarker_full.task [--population refs/population_2d.pkl]
                          [--video clip.mp4] [--camera 0] [--log session.csv]
Exercises: r_arm_abduction, r_arm_vw, r_pushup, r_leg_abduction, r_lunge, r_squat (or any 2D configuration in
dks/configs.py). The population file supplies the robust scales (build it once with
build_population_reference.py rehab_c17 refs/population_2d.pkl); without it the scales come from the three
calibration repetitions and the measurement-noise floors. Press q to quit.
Requires: mediapipe, opencv-python. Pose model: pose_landmarker_full.task from the MediaPipe model page."""
import argparse, csv, time
import numpy as np
from dks.realtime import StreamingDKS
from dks import personal as P

MPI = dict(l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16, l_hip=23, r_hip=24, l_kn=25, r_kn=26,
           l_an=27, r_an=28)
VIS_MIN = 0.3


def joints_from_landmarks(lms, w, h):
    """MediaPipe normalized landmarks -> canonical joints in pixels (None where not visible)."""
    if not lms:
        return None
    out = {}
    for k, i in MPI.items():
        p = lms[i]
        out[k] = None if (p.visibility is not None and p.visibility < VIS_MIN) else np.array([p.x * w, p.y * h])
    return out


def draw(frame, joints, status, last):
    import cv2
    if joints:
        for v in joints.values():
            if v is not None:
                cv2.circle(frame, (int(v[0]), int(v[1])), 5, (255, 255, 255), -1)
    y = 36
    for text, colour in ([(status, (255, 255, 255))] +
                         ([(f"Rep {last['index']}: score {last['score']:.2f}", (0, 220, 0) if last['score'] >= 0.5
                            else (0, 0, 255)), (last['message'], (255, 255, 255))] if last else [])):
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
        y += 32


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exercise', required=True)
    ap.add_argument('--model', required=True, help='MediaPipe pose_landmarker_*.task')
    ap.add_argument('--population', help='population reference (.pkl) from build_population_reference.py')
    ap.add_argument('--video', help='video file instead of the webcam')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--k', type=int, default=P.K_DEFAULT, help='calibration repetitions (default 3)')
    ap.add_argument('--log', help='write one row per scored repetition to this CSV file')
    ap.add_argument('--no-window', action='store_true', help='do not open a display window')
    a = ap.parse_args()

    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    pop = P.load_population(a.population)[a.exercise] if a.population else None
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 5 <= fps <= 120 else 30.0
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=a.model), running_mode=vision.RunningMode.VIDEO, num_poses=1))
    dks = StreamingDKS(a.exercise, fps=fps, dim=2, k_cal=a.k, population=pop)
    log = None
    if a.log:
        log = csv.writer(open(a.log, 'w', newline=''))
        log.writerow(['repetition', 'start_frame', 'end_frame', 'score', 'message'] + list(
            ('amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture')))
    status, last, i, t_start = f'Calibration: perform {a.k} correct repetitions', None, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        ts = int(i * 1000 / fps) if a.video else int((time.perf_counter() - t_start) * 1000)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        joints = joints_from_landmarks(res.pose_landmarks[0] if res.pose_landmarks else None, w, h)
        for ev in dks.push(joints):
            if ev['type'] == 'calibration':
                status = (f"Calibration: {ev['n']} of {ev['of']} repetitions" if ev['n'] < ev['of']
                          else 'Calibrated - scoring every repetition')
            else:
                last = ev
                print(f"rep {ev['index']:3d}  score {ev['score']:.2f}  {ev['message']}", flush=True)
                if log:
                    log.writerow([ev['index'], ev['start'], ev['end'], round(ev['score'], 4), ev['message']] +
                                 [round(ev['components'][k], 4) for k in ('amplitude', 'end_range', 'shape', 'tempo',
                                  'smoothness', 'secondary', 'compensation', 'posture')])
        if not a.no_window:
            draw(frame, joints, status, last)
            cv2.imshow('DKS', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        i += 1
    lm.close()
    cap.release()
    if not a.no_window:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
