# TensorRT JNI

The native half of PhotonVision's object detection on NVIDIA Jetsons. It loads a YOLOv8 or YOLO11 `.onnx` model, compiles it for the GPU with TensorRT, and runs it.

It is built on the Jetson, not by Gradle, because it links against the CUDA and TensorRT libraries that JetPack installs. PhotonVision looks for it in `/usr/lib` when it starts. Without it, PhotonVision still runs, but importing a model fails with a message that points here.

The target is JetPack 7.2.1 (Ubuntu 24.04, CUDA 13.2, TensorRT 10.16).

## Build and install

```bash
sudo apt install nvidia-jetpack cmake g++
cmake -S tensorrt-jni -B tensorrt-jni/build
cmake --build tensorrt-jni/build
ctest --test-dir tensorrt-jni/build
sudo cmake --install tensorrt-jni/build
sudo systemctl restart photonvision
```

This needs a JDK for `jni.h`. If CMake can't find it, set `JAVA_HOME`.

`-DBUILD_JNI=OFF` builds only the tests of the output decoding, which need neither CUDA nor a Jetson.

## Compiled models

TensorRT compiles a model for one GPU and one TensorRT version, which takes minutes. The result is kept in `tensorrt-cache`, next to the `models` folder in PhotonVision's configuration folder. The file name is a hash of everything the result depends on, so a JetPack update compiles the model again. It is always safe to delete the folder.

## Credits

The engine cache and the TensorRT calls follow [SpectrumJetson](https://github.com/Spectrum3847/SpectrumJetson) by FRC 3847 Spectrum, which is licensed under the GPL-3.0, like PhotonVision.
