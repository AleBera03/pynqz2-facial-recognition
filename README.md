# facial_recognition

## Introduction

**Face recognition** is one of the most studied problems in computer vision. An industry standard is breaking down problem into two distinct sub-tasks:

- **Detection:** detector draws a bounding box around each face found in the frame
- **Recognition:** given a cropped face region (typically the output of a detector), the recognizer tries to match it against a set of known identities

In a real-world pipeline these two stages are always combined. A typical production system works roughly as follows:

1. A **detector** (HAAR cascade, MTCNN, RetinaFace, …) scans each frame and returns one or more face crops
2. Each crop is fed into a **feature extractor** (a deep CNN) that maps the face to a compact, high-dimensional embedding vector. Similar faces should be close together in this embedding space; different identities should be far apart
3. The embedding is then compared against a **database** of enrolled identities, either by nearest-neighbour search or by a lightweight classifier trained on top of the embeddings
4. If the distance to the closest enrolled identity is below a threshold the person is **recognised**, otherwise they are labelled **unknown**

This project implements exactly that pipeline on an embedded FPGA board (Xilinx PynqZ2), where compute resources are severely constrained.

---

## Model — ResNet50 fine-tuned on VGGFace2

The feature extractor used here is a **ResNet50** network pre-trained on MS-Celeb-1M and fine-tuned on [VGGFace2](https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/), a large-scale face dataset containing more than 3 million images of 9 000+ identities. Pre-training on such a dataset gives the model a very strong prior on what facial features are discriminative.

The model (`.prototxt` and `.caffemodel`) come from a similar android existing [project](https://github.com/MeloniZippoProjects/MultimediaProject).

ResNet50 was chosen over more modern alternatives (MobileFaceNet, ArcFace on a MobileNet backbone, etc.) for a very specific reason: **DPU v1.4 compatibility**. The DPU (Deep Processing Unit) IP core synthesised for PynqZ2 is a small B1152 architecture running at 150 MHz with limited on-chip RAM. The DNNDK v3.1 toolchain enforces strict layer and memory constraints, and most lightweight face models rely on layers or memory patterns that cannot be compiled for this target. 

If you run on the board `dexplorer -w` command, then you get all compatible layers with DPU 1.4 module. You will notice that ResNet50 is layer-complint.

The model is quantised with the `decent` tool (8-bit fixed point) and then compiled with `dnnc` into a `.elf` binary that runs natively on the DPU hardware accelerator, without involving the ARM CPU for inference.

---

## Classifier — Nearest Centroid Classifier (NCC)

Once a 2048-D embedding is extracted for a new face, it needs to be matched to a known identity. A **Nearest Centroid Classifier** is used for this task.

### How it works

During **enrollment**, one or more photos are provided for a new identity. Each photo is run through the detector + ResNet50 pipeline to produce embeddings, which are stored in `face_database.csv`. At **recognition** time, every 5 frames the current face crop is embedded and compared with the enrolled identities.

During the build phase, one **centroid** is computed per enrolled identity by averaging all of its stored embeddings and L2-normalising the result. For identity $i$ with $n_i$ stored embeddings $\mathbf{e}_{i,1}, \dots, \mathbf{e}_{i,n_i}$:

$$
\mathbf{m}_i = \frac{1}{n_i} \sum_{j=1}^{n_i} \mathbf{e}_{i,j}
\qquad
\mathbf{c}_i = \frac{\mathbf{m}_i}{\lVert \mathbf{m}_i \rVert_2}
$$

All centroids are stored as rows of a matrix $C \in \mathbb{R}^{N \times 2048}$, where $N$ is the number of enrolled identities.

At inference time, the query embedding $\mathbf{q}$ is also L2-normalised and then compared against every centroid in a single matrix multiplication:

$$
\hat{\mathbf{q}} = \frac{\mathbf{q}}{\lVert \mathbf{q} \rVert_2}
\qquad
\mathbf{s} = \hat{\mathbf{q}} C^{\top} \in \mathbb{R}^{1 \times N}
$$

Because both the query and all centroids are L2-normalised, each element of $\mathbf{s}$ is the **cosine similarity** between the query and a centroid:

$$
s_i = \hat{\mathbf{q}} \cdot \mathbf{c}_i = \cos \theta_i
$$

The identity whose centroid has the highest similarity is selected as the prediction:

$$
k = \arg\max_{i} s_i
$$

If $s_k < \tau$, the face is labelled `unknown`. The threshold $\tau$ is `NCC_UNKNOWN_THRESHOLD` (default `0.55`).

The threshold depends on the compiled model and on the preprocessing: tune it again when either changes.

---

## Common issues

This project doesn't properly work on single-shot sample. In addition, sometimes program confuses a not registered person with an enrolled one.

---

## Board — Xilinx PynqZ2

The [PynqZ2](https://www.tulembedded.com/FPGA/ProductsPYNQ-Z2.html) is a low-cost FPGA development board based on the **Xilinx Zynq-7020 SoC**, which integrates a dual-core ARM Cortex-A9 processor and Xilinx 7-series FPGA fabric on the same chip.

Key hardware characteristics relevant to this project:

| Feature | Value |
|---|---|
| SoC | Xilinx Zynq XC7Z020 |
| ARM CPU | Dual-core Cortex-A9 @ 650 MHz |
| FPGA fabric | 85k logic cells |
| On-chip RAM | 4.9 Mb BRAM |
| External RAM | 512 MB DDR3 |
| DPU core | B1152, v1.4.0 @ 150 MHz |
| OS | Petalinux 2019.2 (Yocto-based) |

The **DPU IP** (Deep Processing Unit) is a programmable inference engine synthesised in the FPGA fabric. It offloads the ResNet50 forward pass from the ARM CPU, providing a significant speedup for the feature extraction step. The ARM CPU handles everything else: camera capture via GStreamer, face detection (HAAR or LBP cascade), NCC classification, HTTP streaming, and the command-line interface.

---

## Repository structure

```
board/
├── facial_recognition/     <-- board-side application
host/
├── docker-dnndk/           <-- Docker container for model compilation
    └── models/resnet50/    <-- quantization and compilation scripts for resnet50
```

Refer to the individual `README` files inside each folder for detailed setup and usage instructions.
