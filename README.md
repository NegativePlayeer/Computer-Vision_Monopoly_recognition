# Monopoly game recognition

![Python](https://img.shields.io/badge/Python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-contrib-green)

Computer Vision Project 2 – recognizing the state of a Monopoly Millionaire game from video using classical image/video processing (OpenCV, no neural networks).

## Authors

- Dawid Łuka
- Jakub Krzoska

## Requirements

Python 3.12

## Installation

```bash
# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset

Videos are stored on Google Drive: https://drive.google.com/drive/folders/1nV9r6FE76yOk8z7IFn4YuhASmmLOsCnY

Download them and place them in `data/` (e.g. `data/easy_1.mp4`).

## How to run

1. Open `notebooks/main.ipynb` in Jupyter.
2. Run the first cell – a dropdown with all videos from `data/` will appear.
3. Select a video from the dropdown.
4. Run the remaining cells – the annotated video is saved to `output/`.

## Project structure

```text
monopoly-cv/
├── src/          # source code (Python modules)
├── notebooks/    # Jupyter notebooks
├── data/         # reference images (videos are downloaded from Google Drive, not tracked by git)
├── annotations/  # ground-truth CSV files
└── output/       # results (not tracked by git)
```
