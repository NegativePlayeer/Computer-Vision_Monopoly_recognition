import cv2 as cv
import matplotlib.pyplot as plt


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
