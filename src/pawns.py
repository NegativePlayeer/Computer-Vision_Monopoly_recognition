import cv2 as cv
import numpy as np
from src.fields import BOARD_SIZE, CORNER

# ============== Krok 4 - Pionki ==============

RED = ((168, 120, 40), (180, 255, 255))     # czerwony pionek (H≈172), bez różu pasków i skóry
GREEN = ((45, 110, 40), (85, 255, 255))     # zielony pionek i domki
PAWN_MAX_HUE = 67                           # pionek H≈64, domki H≈71
MIN_AREA = 150

class PawnDetector:
  def __init__(self, clean, size=BOARD_SIZE):
    hsv = cv.cvtColor(clean, cv.COLOR_BGR2HSV)
    kernel = np.ones((9, 9), np.uint8)
    self.printed_red = cv.dilate(cv.inRange(hsv, *RED), kernel)
    self.printed_green = cv.dilate(cv.inRange(hsv, *GREEN), kernel)
    c = int(CORNER * size)
    self.ring = np.full((size, size), 255, np.uint8)
    self.ring[c:size - c, c:size - c] = 0

  def blobs(self, hsv, color, printed):
    mask = cv.inRange(hsv, *color) & ~printed & self.ring
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv.contourArea(c) >= MIN_AREA]

  def detect(self, board):
    hsv = cv.cvtColor(board, cv.COLOR_BGR2HSV)
    red = self.blobs(hsv, RED, self.printed_red)
    green = self.blobs(hsv, GREEN, self.printed_green)
    pawns = {}
    if red:
      pawns['red'] = cv.boundingRect(max(red, key=cv.contourArea))
    trees = [c for c in green if mean_hue(hsv, c) < PAWN_MAX_HUE]
    if trees:
      pawns['green'] = cv.boundingRect(max(trees, key=cv.contourArea))
    return pawns

def mean_hue(hsv, contour):
  mask = np.zeros(hsv.shape[:2], np.uint8)
  cv.drawContours(mask, [contour], -1, 255, -1)
  return cv.mean(hsv, mask)[0]

def box_center(box):
  x, y, w, h = box
  return x + w / 2, y + h / 2
