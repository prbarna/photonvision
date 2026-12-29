# NAPA with CUDA (experiment)

PhotonVision runs [NAPA](https://github.com/zwatx/NAPA), a fast AprilTag detector, on the CPU. This tests whether a GPU could make it faster. It can't, so **PhotonVision doesn't use anything in this folder.** It is here so that the measurement can be repeated.

## What runs on the GPU

NAPA samples a grid of pixels, marks the dark ones, groups them into blobs, and then fits and decodes only the blobs that could be tags. Marking the dark pixels is the one step that does the same simple work everywhere in the image, so it is the step that suits a GPU. With a **Min Tag Size** of 21 or less NAPA looks at every pixel, and `napa_cuda.cu` does this step. Above that it looks at a quarter of the pixels or fewer, and stays on the CPU.

- `patches/` adds a hook to NAPA that lets something else mark the dark pixels.
- `dense_threshold.h` is the work itself. The GPU and the CPU test both run it.
- `napa_cuda.cu` runs it on the GPU.
- `test/` checks that the marks and the detections are exactly NAPA's own, and compares the speed.

## Results

**The GPU makes NAPA slower.** This is on a Jetson Orin Nano with JetPack 7.2.1 in its 25W mode, with a Min Tag Size of 16. The detections were exactly the same. Times are medians in milliseconds.

| Image | Threads | NAPA on the CPU | With the GPU | If the GPU took no time |
| --- | --- | --- | --- | --- |
| 1280x720, 3 tags | 1 | 2.61 | 3.95 | 2.41 |
| 1280x720, 3 tags | 4 | 1.76 | 3.81 | 2.73 |
| 1280x720, 2 tags | 1 | 1.42 | 1.84 | 1.23 |
| 1280x720, 2 tags | 4 | 0.70 | 1.21 | 0.65 |
| 1280x720, 66 tags | 1 | 5.73 | 7.04 | 5.61 |
| 1280x720, 66 tags | 4 | 3.05 | 5.69 | 3.00 |
| 1920x1080, 1 tag | 1 | 1.42 | 2.23 | 1.13 |
| 1920x1080, 1 tag | 4 | 0.98 | 1.98 | 1.03 |

The last column is the most that a faster GPU version of this step could gain, which is at most 0.3 ms. NAPA spends its time on grouping, fitting and decoding instead. The clocks weren't locked, so differences of a few tenths of a millisecond may be noise.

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
