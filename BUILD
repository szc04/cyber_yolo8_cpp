# BUILD
package(default_visibility = ["//visibility:public"])

cc_binary(
    name = "camera_node",
    srcs = [
        "nodes/camera_node.cc",
        "proto/detection.pb.cc",
    ],
    hdrs = ["proto/detection.pb.h"],
    deps = [
        "//cyber",
        "@opencv//:opencv",
    ],
)

cc_binary(
    name = "detect_node",
    srcs = [
        "nodes/detect_node.cc",
        "proto/detection.pb.cc",
    ],
    hdrs = ["proto/detection.pb.h"],
    deps = [
        "//cyber",
        "@opencv//:opencv",
        "@onnxruntime//:onnxruntime",
    ],
    copts = ["-O3", "-march=native"],
)

cc_binary(
    name = "display_node",
    srcs = [
        "nodes/display_node.cc",
        "proto/detection.pb.cc",
    ],
    hdrs = ["proto/detection.pb.h"],
    deps = [
        "//cyber",
        "@opencv//:opencv",
    ],
)