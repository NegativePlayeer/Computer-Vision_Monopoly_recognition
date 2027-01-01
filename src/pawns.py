import cv2 as cv
import numpy as np

from src.board import field_at, find_board, order_corners, warp_table
from src.video import FRAME_SIZE, read_frame, video_info

RED_LOW, RED_HIGH = (168, 130, 60), (179, 255, 255)
GREEN_LOW, GREEN_HIGH = (50, 100, 40), (85, 255, 255)
GREEN_WIDE_LOW = (50, 70, 20)
MIN_LENGTH = 35
CHECK_EVERY = 60


def compute_alpha(frame):
    return 60 / cv.cvtColor(frame, cv.COLOR_BGR2GRAY).mean()


def color_mask(frame, low, high):
    light = cv.convertScaleAbs(frame, alpha=compute_alpha(frame))
    hsv = cv.cvtColor(light, cv.COLOR_BGR2HSV)
    return cv.inRange(hsv, low, high)


def red_mask(board):
    mask = color_mask(board, RED_LOW, RED_HIGH)
    return cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((9, 9), np.uint8))


def green_mask(board):
    mask = color_mask(board, GREEN_LOW, GREEN_HIGH)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def find_prints(masks):
    average = np.mean(masks, axis=0)
    prints = (average > 127).astype(np.uint8) * 255
    return cv.dilate(prints, np.ones((11, 11), np.uint8))


def find_pawn(mask, prints):
    mask = mask.copy()
    mask[prints == 255] = 0
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    pawn, longest = None, MIN_LENGTH
    for contour in contours:
        rect = cv.minAreaRect(contour)
        x, y = rect[0]
        length = max(rect[1])
        if field_at(x, y) is None:
            continue
        if length > longest:
            longest = length
            pawn = rect
    return pawn


def find_corners(path, n_frames):
    found = [find_board(read_frame(path, i)) for i in np.linspace(0, n_frames - 30, 10).astype(int)]
    found = [order_corners(c) for c in found if c is not None]
    return np.median(found, axis=0)


def find_moves(masks, prints, indices):
    moves = []
    last = None
    previous, previous_time = None, 0
    for index, mask in zip(indices, masks):
        pawn = find_pawn(mask, prints)
        if pawn is None:
            continue
        x, y = pawn[0]
        field = field_at(x, y)
        if last is None:
            last = field
        if field != last and field == previous:
            moves.append((previous_time, last, field))
            last = field
        previous, previous_time = field, index / 30
    return moves


def pawn_moves(path):
    n_frames = video_info(path)["n_frames"]
    corners = find_corners(path, n_frames)
    indices = np.arange(0, n_frames - 30, CHECK_EVERY)
    red_masks, green_masks, wide_masks = [], [], []
    for index in indices:
        board, _ = warp_table(read_frame(path, index), corners, margin_x=0, margin_y=0)
        red_masks.append(red_mask(board))
        green_masks.append(green_mask(board))
        wide_masks.append(color_mask(board, GREEN_WIDE_LOW, GREEN_HIGH))
    prints = {"red": find_prints(red_masks), "green": find_prints(wide_masks)}
    moves = {
        "red": find_moves(red_masks, prints["red"], indices),
        "green": find_moves(green_masks, prints["green"], indices),
    }
    return moves, prints, corners


def track_pawn(path, corners, make_mask, prints):
    cap = cv.VideoCapture(str(path))
    n_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    boxes = np.zeros((n_frames, 4), np.int32)
    tracker = None
    for index in range(n_frames):
        if not cap.grab():
            break
        if index % 2:
            continue
        frame = cv.resize(cap.retrieve()[1], FRAME_SIZE, interpolation=cv.INTER_AREA)
        board, _ = warp_table(frame, corners, margin_x=0, margin_y=0)

        if tracker is not None:
            _, box = tracker.update(board)
            boxes[index] = [int(v) for v in box]
        if index % CHECK_EVERY == 0:
            pawn = find_pawn(make_mask(board), prints)
            if pawn is not None:
                box = cv.boundingRect(cv.boxPoints(pawn))
                tracker = cv.TrackerCSRT_create()
                tracker.init(board, box)
                boxes[index] = box
    cap.release()
    return boxes
