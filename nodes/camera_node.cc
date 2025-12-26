// nodes/camera_node.cc
#include "cyber/cyber.h"
#include "cyber/time/rate.h"
#include "../proto/detection.pb.h"
#include <opencv2/opencv.hpp>
#include <vector>

using apollo::cyber::Writer;
using apollo::cyber::Rate;
using cyber_yolo8::Detection;

int main(int argc, char* argv[]) {
    apollo::cyber::Init(argv[0]);
    auto node = apollo::cyber::CreateNode("camera_node");
    auto writer = node->CreateWriter<Detection>("channel/detection");

    cv::VideoCapture cap(0);
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    if (!cap.isOpened()) {
        AERROR << "Cannot open camera!";
        return -1;
    }

    Rate rate(20.0); // 20 FPS
    std::vector<uchar> buffer;

    while (!apollo::cyber::IsShutdown()) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) continue;

        buffer.clear();
        cv::imencode(".jpg", frame, buffer, {cv::IMWRITE_JPEG_QUALITY, 85});

        Detection msg;
        msg.set_image_data(reinterpret_cast<const char*>(buffer.data()), buffer.size());
        msg.set_timestamp(apollo::cyber::Time::Now().ToNanosecond());

        writer->Write(msg);
        rate.Sleep();
    }

    cap.release();
    return 0;
}