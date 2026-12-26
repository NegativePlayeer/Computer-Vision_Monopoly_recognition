import cv2 as cv
import numpy as np
from src.video import sample_frames, median_frame

def find_board(frame):
  gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
  blur = cv.GaussianBlur(gray, (9,9), 0)
  edge = cv.Canny(blur, 25, 75)

  kernel = np.ones((5,5), np.uint8)
  close = cv.morphologyEx(edge, cv.MORPH_CLOSE, kernel)

  contours, _ = cv.findContours(close, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)

  corners = pick_board(contours, min_area=0.2 * frame.shape[0] * frame.shape[1])

  return corners

def pick_board(contours, min_area, eps = 0.02):
  for c in sorted(contours, key=cv.contourArea, reverse=True):
    hull = cv.convexHull(c)
    approx = cv.approxPolyDP(hull, eps*cv.arcLength(hull, True), True)
    if cv.contourArea(approx) > min_area and len(approx) == 4:
      return approx.reshape(4, 2)
  return None

def order_corners(corners):
  by_y = corners[np.argsort(corners[:, 1])]
  top, bottom = by_y[:2], by_y[2:]
  tl, tr = top[np.argsort(top[:, 0])]
  bl, br = bottom[np.argsort(bottom[:, 0])]
  return np.array([tl, tr, br, bl])
 
def warp_table(frame, corners, size=800, margin_x=400, margin_y=200):
  dst = np.array([[margin_x, margin_y], [margin_x + size, margin_y],
                  [margin_x + size, margin_y + size], [margin_x, margin_y + size]], dtype=np.float32)
  H = cv.getPerspectiveTransform(order_corners(corners).astype(np.float32), dst)
  warped = cv.warpPerspective(frame, H, (size + 2 * margin_x, size + 2 * margin_y))
  return warped, H

# ============== Krok 2 - Wykrywanie planszy (SIFT + homografia) ==============

SIFT = cv.SIFT_create()
MATCHER = cv.BFMatcher()

def make_features(image):
  gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
  return SIFT.detectAndCompute(gray, None)

def match_board(frame, template_kp, template_des, scale=0.5, min_matches=15):
  small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
  kp, des = make_features(small)
  matches = MATCHER.knnMatch(template_des, des, k=2)
  good = [m for m, n in matches if m.distance < 0.75 * n.distance]
  if len(good) < min_matches:
    return None
  src = np.float32([template_kp[m.queryIdx].pt for m in good])
  dst = np.float32([kp[m.trainIdx].pt for m in good]) / scale
  H, _ = cv.findHomography(src, dst, cv.RANSAC, 5.0)
  return H

def board_outline(H, size=800):
  corners = np.float32([[0, 0], [size, 0], [size, size], [0, size]]).reshape(-1, 1, 2)
  return cv.perspectiveTransform(corners, H)

def warp_board(frame, H, size=800):
  return cv.warpPerspective(frame, H, (size, size), flags=cv.WARP_INVERSE_MAP)

class BoardTracker:
  def __init__(self, template_kp, template_des, every=10):
    self.template_kp, self.template_des, self.every = template_kp, template_des, every
    self.H = None

  def update(self, frame, idx):
    if idx % self.every == 0 or self.H is None:
      H = match_board(frame, self.template_kp, self.template_des)
      if H is not None:
        self.H = H
    return self.H

# ============== Krok 4 - Czysta plansza (mediana klatek) ==============

def clean_board(video_paths, template_kp, template_des, n=7):
  boards = [warp_board(frame, match_board(frame, template_kp, template_des))
            for path in video_paths for frame in sample_frames(path, n)]
  return median_frame(boards)
