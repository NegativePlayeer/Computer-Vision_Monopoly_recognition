import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from src.fields import N_FIELDS, cell_edges, field_cell, field_at
from src.pawns import box_center


def show(images, titles=None, cols=3, width=6):
  if not isinstance(images, (list, tuple)):
    images = [images]
  titles = titles or [""] * len(images)
  cols = min(cols, len(images))
  rows = (len(images) + cols - 1) // cols
  h, w = images[0].shape[:2]
  fig, axes = plt.subplots(rows, cols, figsize=(width * cols, width * h / w * rows + 0.5), squeeze=False)
  for ax in axes.flat:
    ax.set_visible(False)
  for ax, img, title in zip(axes.flat, images, titles):
    ax.set_visible(True)
    if img.ndim == 2:
      ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    else:
      ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    ax.set_title(title)
  plt.tight_layout()
  plt.show()

# ============== Krok 3 - Siatka pól ==============

def board_quad(x0, y0, x1, y1, H=None):
  quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
  return quad if H is None else cv.perspectiveTransform(quad, H)

def draw_fields(img, H=None, color=(0, 255, 255)):
  edges = cell_edges()
  for i in range(N_FIELDS):
    row, col = field_cell(i)
    quad = board_quad(edges[col], edges[row], edges[col + 1], edges[row + 1], H)
    cv.polylines(img, [quad.astype(np.int32)], True, color, 2)
    cx, cy = quad.reshape(4, 2).mean(axis=0)
    cv.putText(img, str(i), (int(cx) - 10, int(cy) + 6), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
  return img

# ============== Krok 4 - Pionki ==============

def draw_box(img, box, H=None, color=(255, 255, 255), label=''):
  x, y, w, h = box
  quad = board_quad(x, y, x + w, y + h, H).astype(np.int32)
  cv.polylines(img, [quad], True, color, 3)
  x_min, y_min = quad.reshape(4, 2).min(axis=0)
  cv.putText(img, label, (int(x_min), int(y_min) - 8), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
  return img

PAWN_COLORS = {'red': (0, 0, 255), 'green': (0, 255, 0)}

def draw_pawns(img, pawns, H=None):
  for name, box in pawns.items():
    draw_box(img, box, H, PAWN_COLORS[name], f'{name} {field_at(*box_center(box))}')
  return img
