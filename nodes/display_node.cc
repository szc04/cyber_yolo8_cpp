// nodes/display_node.cc
#include "cyber/cyber.h"
#include "../proto/detection.pb.h"
#include <opencv2/opencv.hpp>

using cyber_yolo8::Detection;

void DisplayCallback(const std::shared_ptr<Detection>& msg) {
    std::vector<uchar> buffer(msg->image_data().begin(), msg->image_data().end());
    cv::Mat img = cv::imdecode(buffer, cv::IMREAD_COLOR);
    if (img.empty()) return;

    for (const auto& box : msg->boxes()) {
        cv::Point p1(box.x1(), box.y1());
        cv::Point p2(box.x2(), box.y2());
        cv::rectangle(img, p1, p2, cv::Scalar(0, 255, 0), 2);

        std::string label = box.label() + " " + std::to_string(box.confidence()).substr(0, 4);
        cv::putText(img, label, cv::Point(box.x1(), std::max(0, int(box.y1() - 10))),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }

    cv::imshow("YOLOv8 Detection (C++)", img);
    if (cv::waitKey(1) == 'q') {
        apollo::cyber::SignalHandler::Stop();
    }
}

int main(int argc, char* argv[]) {
    apollo::cyber::Init(argv[0]);
    auto node = apollo::cyber::CreateNode("display_node");
    node->CreateReader<Detection>("channel/result", DisplayCallback);
    apollo::cyber::WaitForShutdown();
    cv::destroyAllWindows();
    return 0;
}