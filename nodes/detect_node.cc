// nodes/detect_node.cc
#include "cyber/cyber.h"
#include "../proto/detection.pb.h"
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>
#include <memory>

using cyber_yolo8::Detection;
using cyber_yolo8::BBox;

// COCO class names for YOLOv8
const std::vector<std::string> CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

class YoloV8Detector {
public:
    explicit YoloV8Detector(const std::string& model_path) : env_(ORT_LOGGING_LEVEL_WARNING, "YOLOv8") {
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options);

        // Get input/output info
        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_->GetInputName(0, allocator);
        output_name_ = session_->GetOutputName(0, allocator);
        auto input_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        auto output_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

        AINFO << "Input name: " << input_name_;
        AINFO << "Output name: " << output_name_;
        AINFO << "Input shape: [" << input_shape[0] << ", " << input_shape[1] << ", "
              << input_shape[2] << ", " << input_shape[3] << "]";
    }

    struct DetectionResult {
        float x1, y1, x2, y2;
        int class_id;
        float confidence;
    };

    std::vector<DetectionResult> Run(const cv::Mat& img, float conf_threshold = 0.5f) {
        cv::Mat resized;
        float scale = Preprocess(img, resized);

        // Create input tensor
        std::array<int64_t, 4> input_shape{1, 3, 640, 640};
        std::vector<float> input_tensor_values(resized.total() * resized.channels());
        memcpy(input_tensor_values.data(), resized.data, input_tensor_values.size() * sizeof(float));

        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input_tensor_values.data(), input_tensor_values.size(),
            input_shape.data(), input_shape.size());

        // Run inference
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            &input_name_, &input_tensor, 1,
            &output_name_, 1);

        auto output_tensor = output_tensors.front().GetTensorMutableData<float>();
        auto output_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        size_t num_boxes = output_shape[2]; // [1, 84, 8400] → 8400 boxes

        std::vector<DetectionResult> results;
        const float* data = output_tensor;

        for (size_t i = 0; i < num_boxes; ++i) {
            const float* box_data = data + i * 84; // each box has 84 values
            float x = box_data[0];
            float y = box_data[1];
            float w = box_data[2];
            float h = box_data[3];

            // Find max class score
            float max_score = -1.0f;
            int class_id = -1;
            for (int c = 0; c < 80; ++c) {
                float score = box_data[4 + c];
                if (score > max_score) {
                    max_score = score;
                    class_id = c;
                }
            }

            if (max_score > conf_threshold && class_id >= 0) {
                // Convert (x,y,w,h) to (x1,y1,x2,y2)
                float x1 = (x - w / 2.0f) / scale;
                float y1 = (y - h / 2.0f) / scale;
                float x2 = (x + w / 2.0f) / scale;
                float y2 = (y + h / 2.0f) / scale;

                results.push_back({x1, y1, x2, y2, class_id, max_score});
            }
        }

        return results;
    }

private:
    float Preprocess(const cv::Mat& img, cv::Mat& out) {
        cv::Mat rgb;
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
        int h = rgb.rows, w = rgb.cols;
        float scale = std::min(640.0f / h, 640.0f / w);
        cv::resize(rgb, rgb, cv::Size(w * scale, h * scale));

        cv::Mat padded = cv::Mat::zeros(640, 640, CV_8UC3);
        padded.setTo(cv::Scalar(114, 114, 114));
        rgb.copyTo(padded(cv::Rect(0, 0, rgb.cols, rgb.rows)));

        padded.convertTo(out, CV_32F, 1.0f / 255.0f); // Normalize to [0,1]
        out = out.t(); // HWC → CHW via transpose trick (or use cv::dnn::blobFromImage)
        cv::transpose(out, out); // Actually, better to use proper CHW conversion

        // Proper CHW conversion
        std::vector<cv::Mat> channels;
        cv::split(padded, channels);
        for (auto& ch : channels) {
            ch.convertTo(ch, CV_32F, 1.0 / 255.0);
        }
        cv::merge(channels, out); // Still HWC
        // Now convert to CHW manually
        cv::Mat chw = cv::Mat::zeros(3, 640 * 640, CV_32F);
        for (int i = 0; i < 3; ++i) {
            cv::Mat channel(channels[i]);
            channel.reshape(1, 1).copyTo(chw.row(i));
        }
        out = chw.reshape(1, {3, 640, 640}); // Reshape to (3,640,640)

        return scale;
    }

    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::string output_name_;
};

std::unique_ptr<YoloV8Detector> g_detector = nullptr;

void DetectionCallback(const std::shared_ptr<Detection>& msg) {
    if (!g_detector) return;

    // Decode image
    std::vector<uchar> buffer(msg->image_data().begin(), msg->image_data().end());
    cv::Mat img = cv::imdecode(buffer, cv::IMREAD_COLOR);
    if (img.empty()) return;

    auto results = g_detector->Run(img, 0.5f);

    Detection out_msg;
    out_msg.set_image_data(msg->image_data());
    out_msg.set_timestamp(msg->timestamp());

    for (const auto& res : results) {
        if (res.class_id < 0 || res.class_id >= static_cast<int>(CLASS_NAMES.size())) continue;
        BBox* bbox = out_msg.add_boxes();
        bbox->set_x1(res.x1);
        bbox->set_y1(res.y1);
        bbox->set_x2(res.x2);
        bbox->set_y2(res.y2);
        bbox->set_label(CLASS_NAMES[res.class_id]);
        bbox->set_confidence(res.confidence);
    }

    // Publish result
    static auto writer = apollo::cyber::CreateNode("detect_node")
                             ->CreateWriter<Detection>("channel/result");
    writer->Write(out_msg);
}

int main(int argc, char* argv[]) {
    apollo::cyber::Init(argv[0]);

    // Load ONNX model
    std::string model_path = "/home/" + std::string(getenv("USER")) + "/cyber_yolo8_cpp/model/yolov8n.onnx";
    g_detector = std::make_unique<YoloV8Detector>(model_path);

    auto node = apollo::cyber::CreateNode("detect_node");
    node->CreateReader<Detection>("channel/detection", DetectionCallback);

    apollo::cyber::WaitForShutdown();
    return 0;
}