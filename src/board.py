import cv2 as cv
import numpy as np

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