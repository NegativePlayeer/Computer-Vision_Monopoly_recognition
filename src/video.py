import cv2 as cv

FRAME_SIZE = (1280, 720)

def video_info(path):
  cap = cv.VideoCapture(str(path))
  if not cap.isOpened():
    raise FileNotFoundError(f'Cannot open video: {path}')

  fps = cap.get(cv.CAP_PROP_FPS)
  n_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
  width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
  height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
  cap.release()
  return {"fps": fps, "n_frames": n_frames, "width": width,
            "height": height, "duration_s": round(n_frames / fps, 1)}

def frame_time(frame_idx, fps):
  return frame_idx / fps

def read_frame(path, frame_idx, size=FRAME_SIZE):
  cap = cv.VideoCapture(str(path))
  cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)
  ok, frame = cap.read()
  cap.release()
  if not ok:
    raise ValueError(f'Cannot read frame {frame_idx} from {path}')
  return cv.resize(frame, size, interpolation=cv.INTER_AREA)