import cv2 as cv
import numpy as np

# ============== Krok 5 - Wykrywanie kostki ==============

def pip_detector():
  p = cv.SimpleBlobDetector_Params()
  p.minThreshold, p.maxThreshold, p.thresholdStep = 10, 130, 15
  p.filterByColor, p.blobColor = True, 0                       # ciemne plamy
  p.filterByArea, p.minArea, p.maxArea = True, 8, 90           # wielkość oczka w 1080p
  p.filterByCircularity, p.minCircularity = True, 0.6          # okrągłe
  p.filterByInertia, p.minInertiaRatio = True, 0.5             # nie wydłużone
  p.filterByConvexity, p.minConvexity = True, 0.8
  return cv.SimpleBlobDetector_create(p)

class DiceDetector:
  def __init__(self, background, margin=8):
    self.background = cv.cvtColor(background, cv.COLOR_BGR2GRAY)
    self.pips = pip_detector()
    self.margin = margin

  def find_pips(self, hsv):
    v = hsv[..., 2]
    points = []
    for k in self.pips.detect(v):
      x, y = map(int, k.pt)
      r = int(k.size * 1.2) + 2
      ring = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
      bright = np.percentile(ring[..., 2], 75)
      if np.median(ring[..., 1]) < 70 and bright > 70 and v[y, x] < 0.55 * bright:
        points.append((x, y))
    return points

  def is_static(self, gray, x, y, w, h):
    m = self.margin
    patch = gray[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    window = self.background[max(0, y - m - 10):y + h + m + 10, max(0, x - m - 10):x + w + m + 10]
    if window.shape[0] < patch.shape[0] or window.shape[1] < patch.shape[1]:
      return True
    return cv.matchTemplate(window, patch, cv.TM_CCOEFF_NORMED).max() > 0.5

  def detect(self, frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    points = self.find_pips(hsv)
    groups = np.zeros(gray.shape, np.uint8)
    for p in points:
      cv.circle(groups, p, 14, 255, -1)
    contours, _ = cv.findContours(groups, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    best, best_white = None, 0.3
    for c in contours:
      n_pips = sum(cv.pointPolygonTest(c, p, False) >= 0 for p in points)
      x, y, w, h = cv.boundingRect(c)
      if n_pips > 6 or self.is_static(gray, x, y, w, h):
        continue
      white = cv.inRange(hsv[y:y + h, x:x + w], (0, 0, 50), (180, 70, 255)).mean() / 255
      if white > best_white:
        best, best_white = (x, y, w, h), white
    return best
