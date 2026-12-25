#ifndef __IMAGE_PROCESS_H__
#define __IMAGE_PROCESS_H__

#include <cstdint>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "bsnn.h"
#include "bsnn_model_load.h"
#include "zutils.h"

#define IMG_WIDTH  640
#define IMG_HEIGHT 640

// ---------------------------------------------------------------------------
// YOLOv13 raw head (iMoonLab export, Detect.export=True):
//   output0 [1, 84, 8400]  4 box(cx,cy,w,h) + 80 class scores; the v10-style
//   ceiling-free decode is folded into the graph, NMS runs on CPU.
// ---------------------------------------------------------------------------
#define YOLO13_NUM_CLASSES    80
#define YOLO13_ANCHORS        8400
#define CONF_THRESHOLD 0.25f
#define NMS_THRESHOLD  0.45f

// Task kind, auto-detected from the output tensor shape.
enum class Yolov13Task {
    DETECT,
    UNKNOWN,
};

Yolov13Task yolov13_detect_task(const BSNN_MODEL& model);
const char* yolov13_task_name(Yolov13Task task);

// Geometry + timing of the input preprocessing pipeline.
// Model-space -> original-image mapping:  orig = (model - pad) * scale
struct PreprocessInfo {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x   = 0.0f;
    float pad_y   = 0.0f;

    double resize_ms = 0.0;
    double pad_ms   = 0.0;
    double pack_ms  = 0.0;
};

// Letterbox path: resize + 114 padding to 640x640, BGR in / BGR out.
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst);

// Full-resolution BGR -> YUV420(I420) — only for building camera-like test data.
cv::Mat bgr_to_yuv420(const cv::Mat& bgr);

// NV12 path: resize Y/UV planes directly (stretch) + pack NV12 buffer.
PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf);

// Fill the model input buffer from the letterboxed BGR image, following the
// runtime tensor attributes (FP16 NCHW / RGB888 / FP32 ...).
bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len);

// det: [1, 84, 8400] transposed raw predictions + CPU NMS
void yolov13_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                             const cv::Size& orig_size, float conf_threshold,
                             float iou_threshold, std::vector<ObjInfo>& det_objs);

// Common NMS (axis-aligned boxes, input in model space).
void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold);

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result);

std::string class_name(int class_id);           // COCO 80

#endif
