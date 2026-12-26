#ifndef RECOGNITION_H
#define RECOGNITION_H

#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <numeric>
#include <cmath>
#include <mutex>
#include <arm_neon.h>
#include <opencv2/opencv.hpp>
#include <dnndk/n2cube.h>
#include "db.h"

#define DATABASE_PATH "face_database.csv"

// DPU kernel
#define KERNEL_CONV       "face_resnet50"
#define CONV_INPUT_NODE   "conv1_7x7_s2"   // 224x224x3
#define CONV_OUTPUT_NODE  "pool5_7x7_s1"   // 1x1x2048
#define INPUT_W       224
#define INPUT_H       224
#define INPUT_C       3
#define EMBEDDING_DIM 2048

// Mean of the training set (B G R), subtracted from every pixel.
// Same values as mean_value in the .prototxt used to calibrate the ELF
#define MEAN_B 91.4953f
#define MEAN_G 103.8827f
#define MEAN_R 131.0912f

// Minimum cosine similarity with the closest centroid, below it the face is unknown
#define NCC_UNKNOWN_THRESHOLD 0.55f


using namespace std;
using namespace cv;

class face_recognizer
{
private:
    DPUKernel*             kernel_;
    DPUTask*               task_;
    bool                   valid_;
    mutex                  dpu_mtx_;  // makes dpuRunTask thread-safe

    // --- Nearest Centroid Classifier ---
    bool                   ncc_trained_ = false;
    cv::Mat                ncc_centroids_;    // matrix [N_classes x EMBEDDING_DIM], float32, L2-normalized rows
    vector<int>            ncc_class_ids_;    // row index -> person id
    vector<string>         ncc_class_names_;  // row index -> person name

public:
    face_recognizer();
    ~face_recognizer();

    bool is_valid()     const { return valid_; }
    bool ncc_ready()    const { return ncc_trained_; }

    // Extract a 2048-D embedding from the DPU
    vector<float> extract_embedding(const Mat& face_crop_bgr);

    // Compute one centroid per identity, at least 2 identities are required
    bool build_ncc(const vector<identity>& database);

    // Find the identity whose centroid is the closest to query_emb
    // Returns {id, name} or {-1, "unknown"} if the similarity is below threshold
    pair<int,string> identify(const vector<float>& query_emb);
};

void preprocess(const Mat& face_bgr, int8_t* input_addr, float scale);
void l2normalize(vector<float>& v);

#endif
