#include "image_process.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "coco_info.h"

constexpr int kNumDetClasses = YOLO13_NUM_CLASSES;   // COCO

inline cv::Scalar class_color(int class_id)
{
    const int idx = ((class_id % 256) + 256) % 256;
    const int hue = (idx * 37) % 180;
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 220, 255));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b v = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(v[0], v[1], v[2]);
}

// ---------------------------------------------------------------------------
// task auto-detection
// ---------------------------------------------------------------------------
Yolov13Task yolov13_detect_task(const BSNN_MODEL& model)
{
    const auto& attrs = model.GetOutputAttrs();
    if (attrs.size() != 1) {
        return Yolov13Task::UNKNOWN;
    }

    // The raw head is [1, 84, 8400] in memory (channels-first), but runtimes
    // report the dims in different orders: v1.5.x gives [1,1,84,8400] while
    // v1.2.x gives [8400,84,1,1]. Accept either — find the 8400 anchor dim
    // and read the channel dim next to it.
    const bsnn_tensor_attr& a = attrs[0];
    for (int i = 0; i < a.dims_size; ++i) {
        if (a.dims[i] == YOLO13_ANCHORS) {
            int chans = (i > 0) ? static_cast<int>(a.dims[i - 1])
                : ((a.dims_size > 1 && a.dims[1] != 1) ? static_cast<int>(a.dims[1]) : 0);
            if (chans == 4 + YOLO13_NUM_CLASSES) {
                return Yolov13Task::DETECT;
            }
        }
    }
    return Yolov13Task::UNKNOWN;
}

const char* yolov13_task_name(Yolov13Task task)
{
    switch (task) {
        case Yolov13Task::DETECT: return "detect";
        default:                  return "unknown";
    }
}


// preprocessing
namespace {

inline float half_to_float(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (e == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            e = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (e == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((e - 15 + 127) << 23) | (mant << 13);
    }
    return *reinterpret_cast<float*>(&bits);
}

inline float clipf(float v, float lo, float hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

} // namespace

// ---------------------------------------------------------------------------
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst)
{
    const double width  = static_cast<double>(src.cols);
    const double height = static_cast<double>(src.rows);

    const double r = std::min(IMG_WIDTH / width, IMG_HEIGHT / height);

    const int new_w = static_cast<int>(std::lround(width * r));
    const int new_h = static_cast<int>(std::lround(height * r));

    Timer resize_timer;
    resize_timer.reset();
    cv::resize(src, dst, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    const double dw = (IMG_WIDTH - new_w) / 2.0;
    const double dh = (IMG_HEIGHT - new_h) / 2.0;
    const int top    = static_cast<int>(std::lround(dh - 0.1));
    const int bottom = static_cast<int>(std::lround(dh + 0.1));
    const int left   = static_cast<int>(std::lround(dw - 0.1));
    const int right  = static_cast<int>(std::lround(dw + 0.1));

    Timer pad_timer;
    pad_timer.reset();
    cv::copyMakeBorder(dst, dst, top, bottom, left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    const double pad_ms = pad_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = 1.0f / static_cast<float>(r);
    info.scale_y = info.scale_x;
    info.pad_x   = static_cast<float>(left);
    info.pad_y   = static_cast<float>(top);
    info.resize_ms = resize_ms;
    info.pad_ms    = pad_ms;
    return info;
}

cv::Mat bgr_to_yuv420(const cv::Mat& bgr)
{
    cv::Mat i420;
    cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
    return i420;
}

PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf)
{
    const int src_w = src_size.width;
    const int src_h = src_size.height;

    const int uv_w = src_w / 2;
    const int uv_h = src_h / 2;
    const size_t y_src_bytes  = static_cast<size_t>(src_w) * src_h;
    const size_t uv_src_bytes = static_cast<size_t>(uv_w) * uv_h;

    cv::Mat y_plane(src_h, src_w, CV_8UC1, i420.data);
    cv::Mat u_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes);
    cv::Mat v_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes + uv_src_bytes);

    Timer resize_timer;
    resize_timer.reset();

    cv::Mat y_dst, u_dst, v_dst;
    cv::resize(y_plane, y_dst, cv::Size(IMG_WIDTH, IMG_HEIGHT), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(u_plane, u_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(v_plane, v_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);

    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    Timer pack_timer;
    pack_timer.reset();

    const size_t y_bytes  = static_cast<size_t>(IMG_WIDTH) * IMG_HEIGHT;
    const size_t total    = std::max(input_size, y_bytes * 2);
    input_buf.assign(total, 0);

    std::memcpy(input_buf.data(), y_dst.data, y_bytes);

    uint8_t* uv_dst = input_buf.data() + y_bytes;
    for (int row = 0; row < IMG_HEIGHT / 2; ++row) {
        const uint8_t* u = u_dst.ptr<uint8_t>(row);
        const uint8_t* v = v_dst.ptr<uint8_t>(row);
        uint8_t* d = uv_dst + static_cast<size_t>(row) * IMG_WIDTH;
        int col = 0;
        for (; col + 8 <= IMG_WIDTH / 2; col += 8) {
            const uint8x8x2_t uv = {{vld1_u8(u + col), vld1_u8(v + col)}};
            vst2_u8(d + static_cast<size_t>(col) * 2, uv);
        }
        for (; col < IMG_WIDTH / 2; ++col) {
            d[col * 2]     = u[col];
            d[col * 2 + 1] = v[col];
        }
    }

    const double pack_ms = pack_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = static_cast<float>(src_w) / IMG_WIDTH;
    info.scale_y = static_cast<float>(src_h) / IMG_HEIGHT;
    info.pad_x   = 0.0f;
    info.pad_y   = 0.0f;
    info.resize_ms = resize_ms;
    info.pack_ms   = pack_ms;
    return info;
}

namespace {

static void bgr_to_nchw_fp16(const cv::Mat& bgr, __fp16* dst, int h, int w)
{
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    const float32x4_t vscale = vdupq_n_f32(1.0f / 255.0f);

    for (int y = 0; y < h; ++y) {
        const uint8_t* row = bgr.ptr<uint8_t>(y);
        __fp16* rp = dst + static_cast<size_t>(y) * w;
        __fp16* gp = dst + plane + static_cast<size_t>(y) * w;
        __fp16* bp = dst + 2 * plane + static_cast<size_t>(y) * w;

        int x = 0;
        for (; x + 8 <= w; x += 8) {
            const uint8x8x3_t px = vld3_u8(row + static_cast<size_t>(x) * 3);

            const uint16x8_t b16 = vmovl_u8(px.val[0]);
            const uint16x8_t g16 = vmovl_u8(px.val[1]);
            const uint16x8_t r16 = vmovl_u8(px.val[2]);

            const float32x4_t r_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), vscale);
            const float32x4_t r_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), vscale);
            const float32x4_t g_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), vscale);
            const float32x4_t g_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), vscale);
            const float32x4_t b_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), vscale);
            const float32x4_t b_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), vscale);

            vst1q_f16(rp + x, vcombine_f16(vcvt_f16_f32(r_lo), vcvt_f16_f32(r_hi)));
            vst1q_f16(gp + x, vcombine_f16(vcvt_f16_f32(g_lo), vcvt_f16_f32(g_hi)));
            vst1q_f16(bp + x, vcombine_f16(vcvt_f16_f32(b_lo), vcvt_f16_f32(b_hi)));
        }

        for (; x < w; ++x) {
            const uint8_t* p = row + static_cast<size_t>(x) * 3;
            rp[x] = static_cast<__fp16>(p[2] * (1.0f / 255.0f));
            gp[x] = static_cast<__fp16>(p[1] * (1.0f / 255.0f));
            bp[x] = static_cast<__fp16>(p[0] * (1.0f / 255.0f));
        }
    }
}

} // namespace

bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len)
{
    const int h = IMG_HEIGHT;
    const int w = IMG_WIDTH;

    if (bgr.rows != h || bgr.cols != w || bgr.type() != CV_8UC3) {
        fprintf(stderr, "[yolov13] unexpected preprocessed image: %dx%d type=%d\n",
                bgr.cols, bgr.rows, bgr.type());
        return false;
    }

    bool is_nchw = (attr.dorder == BSNN_TENSOR_NCHW);
    if (attr.dims_size >= 4) {
        if (attr.dims[1] == 3) {
            is_nchw = true;
        } else if (attr.dims[3] == 3) {
            is_nchw = false;
        }
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);

    if (attr.ctype == BSNN_TENSOR_RGB888 && attr.dtype == BSNN_TENSOR_UINT8) {
        input_len = plane * 3;
        input_buf.resize(input_len);
        cv::Mat rgb(h, w, CV_8UC3, input_buf.data());
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP16 && is_nchw) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        bgr_to_nchw_fp16(bgr, reinterpret_cast<__fp16*>(input_buf.data()), h, w);
        return true;
    }

    // Generic fallback: NHWC FP16 / FP32.
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    cv::Mat f32;
    rgb.convertTo(f32, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> ch(3);
    cv::split(f32, ch);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        __fp16* dst = reinterpret_cast<__fp16*>(input_buf.data());

        std::vector<cv::Mat> h16(3);
        for (int c = 0; c < 3; ++c) {
            cv::convertFp16(ch[c], h16[c]);
        }

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const __fp16*>(h16[c].data)[i];
            }
        }
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP32) {
        input_len = plane * 3 * sizeof(float);
        input_buf.resize(input_len);
        float* dst = reinterpret_cast<float*>(input_buf.data());

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const float*>(ch[c].data)[i];
            }
        }
        return true;
    }

    fprintf(stderr, "[yolov13] unsupported input dtype: %d (expected FP16)\n",
            static_cast<int>(attr.dtype));
    return false;
}

// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// shared NMS
// ---------------------------------------------------------------------------
static float iou_of(const ObjInfo& a, const ObjInfo& b)
{
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);

    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold)
{
    std::sort(boxes.begin(), boxes.end(),
              [](const ObjInfo& a, const ObjInfo& b) { return a.score > b.score; });

    std::vector<ObjInfo> keep;
    std::vector<bool> removed(boxes.size(), false);

    for (size_t i = 0; i < boxes.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        keep.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            // class-aware NMS
            if (boxes[j].classId != boxes[i].classId) {
                continue;
            }
            if (iou_of(boxes[i], boxes[j]) > iou_threshold) {
                removed[j] = true;
            }
        }
    }
    boxes.swap(keep);
}



// ---------------------------------------------------------------------------
// det: [1, 84, 8400] transposed raw predictions + CPU NMS
// ---------------------------------------------------------------------------
void yolov13_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold, std::vector<ObjInfo>& det_objs)
{
    det_objs.clear();

    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return;
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];

    // Total elements and layout detection. Graph output is [1, 84, 8400]
    // (NCHW: 84 channels x 8400 anchors).
    int64_t numel = 1;
    for (int i = 0; i < attr.dims_size; ++i) {
        numel *= static_cast<int64_t>(attr.dims[i]);
    }
    const int anchors = 8400;
    const int chans   = 4 + kNumDetClasses; // 84
    if (numel < static_cast<int64_t>(anchors) * chans) {
        fprintf(stderr, "[yolov13] det output too small: %lld\n",
                static_cast<long long>(numel));
        return;
    }

    cv::Mat raw;
    if (attr.dtype == BSNN_TENSOR_FP16) {
        raw = cv::Mat(chans, anchors, CV_32F);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int c = 0; c < chans; ++c) {
            float* row = raw.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * anchors;
            for (int a = 0; a < anchors; ++a) {
                row[a] = half_to_float(p[a]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        raw = cv::Mat(chans, anchors, CV_32F, mem->va);
    } else {
        fprintf(stderr, "[yolov13] det unsupported dtype %d\n", static_cast<int>(attr.dtype));
        return;
    }

    // Memory layout is channels-first [84, 8400] on every runtime checked
    // (v1.2.x and v1.5.x alike); only the reported dims *order* differs, so
    // always decode channels-first and ignore the dim permutation.
    (void)attr;

    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    // Score-first gate: read class scores (rows 4..83) and threshold before box.
    const float* cls_base = reinterpret_cast<const float*>(raw.ptr<float>(4));

    std::vector<ObjInfo> cands;
    cands.reserve(256);

    for (int a = 0; a < anchors; ++a) {
        const float* scores = cls_base + static_cast<size_t>(a);
        int best_cls = 0;
        float best_score = scores[0];
        for (int c = 1; c < kNumDetClasses; ++c) {
            const float s = scores[static_cast<size_t>(c) * anchors];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (!(best_score >= conf_threshold)) {
            continue;
        }

        const float* box = raw.ptr<float>(0) + a;
        const float cx = box[0];
        const float cy = box[static_cast<size_t>(1) * anchors];
        const float w  = box[static_cast<size_t>(2) * anchors];
        const float h  = box[static_cast<size_t>(3) * anchors];

        float x1 = (cx - w * 0.5f - pad_x) * scale_x;
        float y1 = (cy - h * 0.5f - pad_y) * scale_y;
        float x2 = (cx + w * 0.5f - pad_x) * scale_x;
        float y2 = (cy + h * 0.5f - pad_y) * scale_y;

        x1 = clipf(x1, 0.0f, img_w - 1.0f);
        y1 = clipf(y1, 0.0f, img_h - 1.0f);
        x2 = clipf(x2, 0.0f, img_w - 1.0f);
        y2 = clipf(y2, 0.0f, img_h - 1.0f);

        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) {
            continue;
        }

        ObjInfo obj;
        obj.classId = best_cls;
        obj.score   = best_score;
        obj.x1 = x1;
        obj.y1 = y1;
        obj.x2 = x2;
        obj.y2 = y2;
        obj.area = (x2 - x1) * (y2 - y1);
        cands.push_back(obj);
    }

    nms_boxes(cands, iou_threshold);
    det_objs = std::move(cands);
}



// ---------------------------------------------------------------------------
// drawing
// ---------------------------------------------------------------------------
std::string class_name(int class_id)
{
    if (class_id >= 0 && class_id < kNumDetClasses) {
        return coco_classes[class_id + 1]; // skip "__background__"
    }
    return std::to_string(class_id);
}

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result)
{
    const int thickness =
        std::max(1, static_cast<int>(std::lround(std::min(img.rows, img.cols) / 400.0)));
    const double font_scale = 0.55;

    for (const auto& obj : result) {
        const cv::Scalar color = class_color(obj.classId);

        int x1 = static_cast<int>(std::lround(obj.x1));
        int y1 = static_cast<int>(std::lround(obj.y1));
        int x2 = static_cast<int>(std::lround(obj.x2));
        int y2 = static_cast<int>(std::lround(obj.y2));

        x1 = std::min(std::max(x1, 0), img.cols - 1);
        x2 = std::min(std::max(x2, 0), img.cols - 1);
        y1 = std::min(std::max(y1, 0), img.rows - 1);
        y2 = std::min(std::max(y2, 0), img.rows - 1);

        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, thickness,
                      cv::LINE_AA);

        char label[128];
        std::snprintf(label, sizeof(label), "%s %.2f", class_name(obj.classId).c_str(),
                      static_cast<double>(obj.score));

        int base = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                            font_scale, 1, &base);
        const int ty = (y1 - ts.height - 4 > 0) ? (y1 - ts.height - 4)
                                                : (y1 + ts.height + 4);

        cv::rectangle(img, cv::Point(x1, ty - ts.height - 4),
                      cv::Point(x1 + ts.width + 6, ty + base), color, cv::FILLED);
        cv::putText(img, label, cv::Point(x1 + 3, ty - 2), cv::FONT_HERSHEY_SIMPLEX,
                    font_scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

