"""Run MediaPipe Pose Landmarker (full, VIDEO mode) on every REHAB24-6 video.
Saves <out>/<ExN>/<video>.npz with img (T,33,3: x_px, y_px, visibility), world (T,33,3, m),
and per-frame inference time (ms). Usage: python extract_mediapipe.py <videos dir> <model.task> <out dir> [n_workers]"""
import sys, os, glob, time
import numpy as np
from multiprocessing import Pool


def run(args):
    path, model, out = args
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    dst = os.path.join(out, os.path.basename(os.path.dirname(path)), os.path.basename(path).replace('.mp4', '.npz'))
    if os.path.exists(dst):
        return dst, 'skip'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=model),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    img, world, ms = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
        ms.append((time.perf_counter() - t0) * 1000)
        if r.pose_landmarks:
            img.append([[p.x * w, p.y * h, p.visibility] for p in r.pose_landmarks[0]])
            world.append([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]])
        else:
            img.append(np.full((33, 3), np.nan).tolist()); world.append(np.full((33, 3), np.nan).tolist())
        i += 1
    lm.close()
    np.savez_compressed(dst, img=np.array(img, np.float32), world=np.array(world, np.float32),
                        ms=np.array(ms, np.float32), fps=fps, size=np.array([w, h]))
    return dst, f'{i} frames, {np.mean(ms):.1f} ms/frame'


if __name__ == '__main__':
    vids, model, out = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    files = sorted(glob.glob(os.path.join(vids, '**', '*.mp4'), recursive=True))
    files.sort(key=lambda f: ('Camera18' in f, -os.path.getsize(f)))   # camera 17 first
    with Pool(n) as p:
        for dst, msg in p.imap_unordered(run, [(f, model, out) for f in files]):
            print(os.path.basename(dst), msg, flush=True)
