# TensorRT JNI

The native half of PhotonVision's object detection on NVIDIA Jetsons. It loads a YOLOv8 or YOLO11 `.onnx` model, compiles it for the GPU with TensorRT, and runs it.

It is built on the Jetson, not by Gradle, because it links against the CUDA and TensorRT libraries that JetPack installs. PhotonVision looks for it in `/usr/lib` when it starts. Without it, PhotonVision still runs, but importing a model fails with a message that points here.

The target is JetPack 7.2.1 (Ubuntu 24.04, CUDA 13.2, TensorRT 10.16).

## Build and install

```bash
TRT=10.16.2.10-1+cuda13.2
sudo apt install cmake g++ openjdk-25-jdk-headless cuda-toolkit-13-2 \
  libnvinfer-dev=$TRT libnvinfer-headers-dev=$TRT libnvinfer-safe-headers-dev=$TRT libnvinfer10=$TRT \
  libnvonnxparsers-dev=$TRT libnvonnxparsers10=$TRT
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-arm64
cmake -S tensorrt-jni -B tensorrt-jni/build
cmake --build tensorrt-jni/build
ctest --test-dir tensorrt-jni/build
sudo cmake --install tensorrt-jni/build
sudo systemctl restart photonvision
```

Don't install `nvidia-jetpack` for this. It now installs JetPack 7.2.2's TensorRT 11.4, which this code isn't written for.

The JDK is only needed for `jni.h`. If yours is somewhere else, change `JAVA_HOME`.

`-DBUILD_JNI=OFF` builds only the tests of the output decoding, which need neither CUDA nor a Jetson.

## Compiled models

TensorRT compiles a model for one GPU and one TensorRT version, which takes minutes. The result is kept in `tensorrt-cache`, next to the `models` folder in PhotonVision's configuration folder. The file name is a hash of everything the result depends on, so a JetPack update compiles the model again. It is always safe to delete the folder.

## Credits

The engine cache and the TensorRT calls follow [SpectrumJetson](https://github.com/Spectrum3847/SpectrumJetson) by FRC 3847 Spectrum, which is licensed under the GPL-3.0, like PhotonVision.
