# NAPA with CUDA (experiment)

PhotonVision runs [NAPA](https://github.com/zwatx/NAPA), a fast AprilTag detector, on the CPU. This tests whether a GPU could make it faster. **PhotonVision doesn't use anything in this folder.** It is here to measure on a Jetson first.

## What runs on the GPU

NAPA samples a grid of pixels, marks the dark ones, groups them into blobs, and then fits and decodes only the blobs that could be tags. Marking the dark pixels is the one step that does the same simple work everywhere in the image, so it is the step that suits a GPU. With a **Min Tag Size** of 21 or less NAPA looks at every pixel, and `napa_cuda.cu` does this step. Above that it looks at a quarter of the pixels or fewer, and stays on the CPU.

- `patches/` adds a hook to NAPA that lets something else mark the dark pixels.
- `dense_threshold.h` is the work itself. The GPU and the CPU test both run it.
- `napa_cuda.cu` runs it on the GPU.
- `test/` checks that the marks and the detections are exactly NAPA's own, and compares the speed.

## Results so far

On an x86 PC (Intel Xeon, 2.3 GHz), with one thread and a Min Tag Size of 16, NAPA took 0.86 ms for a 1280x720 image from `test-resources/testimages/2024`. If a GPU marked the dark pixels in no time at all, it would take 0.79 ms. The time goes into grouping, fitting and decoding instead. A real GPU also needs time to start and to hand back its result, so there may be no gain.

It hasn't run on a GPU yet. A Jetson has a slower CPU, so the numbers there can differ.

## Running

This needs CMake 3.28 or later, and the CUDA toolkit from JetPack. From this folder:

```bash
export PATH=$PATH:/usr/local/cuda/bin
cmake -B ~/napa-cuda && cmake --build ~/napa-cuda
~/napa-cuda/cuda_threshold_test                # Are the results the same?
~/napa-cuda/cuda_threshold_test image.pgm ...  # How long does it take?
```

Images must be 8-bit grayscale PGM files. Without CUDA, add `-DNAPA_CUDA=OFF` to build only `cpu_threshold_test`, which runs the same code on the CPU.

## License

NAPA is by Zachary Wilson and licensed under GPL-3.0-only.
