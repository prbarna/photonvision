# NVIDIA Jetson Object Detection

## How it works

PhotonVision runs object detection on the GPU of an NVIDIA Jetson by use of [TensorRT](https://developer.nvidia.com/tensorrt), and the JNI code in the `tensorrt-jni` folder of the PhotonVision repository. It is written for the Orin Nano on JetPack 7.2.1.

The JNI library is not part of the PhotonVision JAR. Follow the README in `tensorrt-jni` to build and install it on the Jetson.

## Supported models

PhotonVision currently ONLY supports Ultralytics YOLOv8 and YOLOv11 detection models in `.onnx` format, exported without NMS and with 32-bit float inputs and outputs. Other models require different post-processing code and will NOT work. No models are included for the Jetson, so you need to import one.

## Converting Custom Models

On any computer, run:

```bash
pip install ultralytics
yolo export model=best.pt format=onnx imgsz=640
```

Then import the `.onnx` file in the settings, with the labels in the order that the model was trained with.

:::{warning}
The import compiles the model for the Jetson's GPU, which takes a few minutes. The same happens again the first time that a model is used after a JetPack update, so do that before a competition.
:::
