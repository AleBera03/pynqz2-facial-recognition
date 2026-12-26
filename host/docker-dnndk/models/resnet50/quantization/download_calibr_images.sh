#!/bin/bash

# Creates ./images/<0..999>.jpg: face crops used by decent to choose the int8 scales

# the conda environment of the container has OpenCV with the face cascade
PY="$HOME/anaconda3/envs/decent/bin/python"
[[ -x $PY ]] || PY=python3

exec "$PY" download_calibr_images.py
