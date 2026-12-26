# Reads photos from the dataset
# Crops the faces with the same cascade used on the board and saves them as 224x224 images
# No contrast change here: the mean is subtracted by the data layer of the .prototxt

import io
import os
import shutil
import sys
import time
import zipfile
from urllib.request import Request, urlopen

import cv2
import numpy as np

N = 1000             # decent reads at most calib_iter (100) * batch_size (10) images
FACES_PER_PHOTO = 3  # at most, to have many different people
MIN_FACE = 80        # pixels
OUTPUT_DIR = "images"
TMP_DIR = OUTPUT_DIR + ".part"
URL = "https://www.kaggle.com/api/v1/datasets/download/fareselmenshawii/face-detection-dataset"


class RemoteFile(io.RawIOBase):
    """Remote file read in blocks through HTTP range requests, so zipfile can open it."""

    def __init__(self, url):
        # Kaggle redirects to the storage server: it is contacted only once
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        if self.pos >= end:
            return 0
        request = Request(self.url, headers={"Range": "bytes={}-{}".format(self.pos, end - 1)})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def photos():
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 8 << 20)) as z:
        for info in sorted(z.infolist(), key=lambda i: i.header_offset):
            if info.filename.startswith("images/train/") and not info.is_dir():
                img = cv2.imdecode(np.frombuffer(z.read(info), np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    yield img


def main():
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR)

    count = 0
    for img in photos():
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        faces = cascade.detectMultiScale(gray, 1.1, 5, 0, (MIN_FACE, MIN_FACE))
        for x, y, w, h in sorted(faces, key=lambda f: -f[2] * f[3])[:FACES_PER_PHOTO]:
            face = cv2.resize(img[y:y + h, x:x + w], (224, 224), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite("{}/{}.jpg".format(TMP_DIR, count), face, [cv2.IMWRITE_JPEG_QUALITY, 100])
            count += 1
            if count % 100 == 0:
                print("[CALIBR] {}/{} faces".format(count, N), flush=True)
            if count == N:
                # renamed only when complete, so quant.sh never uses a partial set
                shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
                os.rename(TMP_DIR, OUTPUT_DIR)
                return
    sys.exit("[CALIBR] only {} of {} faces found".format(count, N))


if __name__ == "__main__":
    main()
