/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

// Checks that a threshold hook gives exactly NAPA's own bits and detections,
// and compares their speed. Usage: test [image.pgm ...]. Without images it uses
// made-up ones.

// For NAPA's internals.
#include <stdio.h>
#include <time.h>

#include "napa_core.c"

int TestThreshold(void* context, const napa_dense_level* level);

static int hook_calls, wrong_bits;

// Fills in the bits with NAPA and with the hook, and compares them.
static int compare_threshold(void* context, const napa_dense_level* level) {
  napa_detector* det = context;
  const size_t words = (size_t)level->bit_stride * level->height;
  uint64_t* expected = malloc(words * sizeof(uint64_t));
  memset(level->bits, 0, words * sizeof(uint64_t));
  label_context ctx = label_context_for(det);
  threshold_context(&ctx, NULL, level->width, level->height, 1, 0, 0, 0,
                    (level->height + TILE - 1) / TILE, 0);
  memcpy(expected, level->bits, words * sizeof(uint64_t));

  memset(level->bits, 0xff, words * sizeof(uint64_t));
  const int status = TestThreshold(NULL, level);
  if (status == 0) {
    hook_calls++;
    for (int y = 0; y < level->height; y++)
      if (!level->tile_rows[y / TILE])
        memset(level->bits + (size_t)y * level->bit_stride, 0,
               level->bit_stride * sizeof(uint64_t));
    wrong_bits += memcmp(expected, level->bits, words * sizeof(uint64_t)) != 0;
  }
  free(expected);
  return status;
}

// Repeats the hook's first answer. Shows how fast NAPA would be if the hook
// took no time.
static struct {
  int ready, status;
  uint64_t* bits;
  uint8_t* tile_rows;
} replay;

static int replay_threshold(void* context, const napa_dense_level* level) {
  (void)context;
  const size_t bits =
      (size_t)level->bit_stride * level->height * sizeof(uint64_t);
  const size_t rows = (size_t)(level->height + TILE - 1) / TILE;
  if (!replay.ready) {
    replay.ready = 1;
    replay.status = TestThreshold(NULL, level);
    replay.bits = realloc(replay.bits, bits),
    replay.tile_rows = realloc(replay.tile_rows, rows);
    memcpy(replay.bits, level->bits, bits),
        memcpy(replay.tile_rows, level->tile_rows, rows);
  } else if (replay.status == 0) {
    memcpy(level->bits, replay.bits, bits),
        memcpy(level->tile_rows, replay.tile_rows, rows);
  }
  return replay.status;
}

static double milliseconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int by_value(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

enum { MAX_TAGS = 1024, WARMUP = 10, RUNS = 101 };

static double median_time(napa_detector* det, const uint8_t* image, int width,
                          int height, int stride, const napa_params* params) {
  static napa_detection out[MAX_TAGS];
  double times[RUNS];
  for (int k = -WARMUP; k < RUNS; k++) {
    const double start = milliseconds();
    napa_detect(det, image, width, height, stride, params, out, MAX_TAGS);
    if (k >= 0) times[k] = milliseconds() - start;
  }
  qsort(times, RUNS, sizeof times[0], by_value);
  return times[RUNS / 2];
}

// Returns whether the hook passed.
static int check(const char* name, const uint8_t* image, int width, int height,
                 int stride, int min_tag_px, int threads, int timed) {
  static napa_detection plain[MAX_TAGS], hooked[MAX_TAGS];
  const napa_params params = {min_tag_px, 3, 20, 22, 25, 2};
  napa_detector* det = napa_create();
  napa_set_threads(det, threads);
  memset(plain, 0, sizeof plain), memset(hooked, 0, sizeof hooked);
  const int count =
      napa_detect(det, image, width, height, stride, &params, plain, MAX_TAGS);
  hook_calls = wrong_bits = 0;
  napa_set_dense_threshold(det, compare_threshold, det);
  const int hooked_count =
      napa_detect(det, image, width, height, stride, &params, hooked, MAX_TAGS);
  int same = count == hooked_count;
  for (int k = 0; same && k < count; k++)
    same =
        plain[k].id == hooked[k].id && plain[k].hamming == hooked[k].hamming &&
        plain[k].decision_margin == hooked[k].decision_margin &&
        !memcmp(plain[k].corners, hooked[k].corners, sizeof plain[k].corners);
  const int passed = same && !wrong_bits;
  printf(
      "%-28.28s %4dx%-4d min %2d, %d threads: %3d tags, hook used %d times, %s",
      name, width, height, min_tag_px, threads, count, hook_calls,
      passed ? "same" : "DIFFERENT");
  if (timed && hook_calls) {
    napa_set_dense_threshold(det, NULL, NULL);
    const double without =
        median_time(det, image, width, height, stride, &params);
    napa_set_dense_threshold(det, TestThreshold, NULL);
    const double with = median_time(det, image, width, height, stride, &params);
    replay.ready = 0;
    napa_set_dense_threshold(det, replay_threshold, NULL);
    const double limit =
        median_time(det, image, width, height, stride, &params);
    printf(", %.2f ms without it, %.2f ms with it, %.2f ms if it took no time",
           without, with, limit);
  }
  printf("\n");
  napa_destroy(det);
  return passed;
}

static uint32_t random_state = 1;
static int random_below(int n) {
  random_state = random_state * 1664525u + 1013904223u;
  return (int)((random_state >> 8) % (uint32_t)n);
}

static void fill(uint8_t* image, int width, int height, int x, int y, int w,
                 int h, int value) {
  for (int v = y < 0 ? 0 : y; v < y + h && v < height; v++)
    for (int u = x < 0 ? 0 : x; u < x + w && u < width; u++)
      image[(size_t)v * width + u] = (uint8_t)value;
}

// Tags and boxes on a grey background with some noise.
static void draw(uint8_t* image, int width, int height, int noise) {
  fill(image, width, height, 0, 0, width, height, 120);
  for (int k = 0; k < 150; k++)
    fill(image, width, height, random_below(width), random_below(height),
         1 + random_below(60), 1 + random_below(60), random_below(256));
  for (int k = 0; k < 30; k++) {
    const int cell = 1 + random_below(6), x = random_below(width) - cell,
              y = random_below(height) - cell;
    uint64_t code;
    napa_tag36h11_code(k, &code);
    fill(image, width, height, x, y, 10 * cell, 10 * cell, 220);
    fill(image, width, height, x + cell, y + cell, 8 * cell, 8 * cell, 30);
    for (int bit = 0; bit < 36; bit++)
      if (code >> (35 - bit) & 1)
        fill(image, width, height, x + (2 + bit % 6) * cell,
             y + (2 + bit / 6) * cell, cell, cell, 220);
  }
  if (noise)
    for (size_t k = 0; k < (size_t)width * height; k++) {
      const int value = image[k] + random_below(2 * noise + 1) - noise;
      image[k] = (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value);
    }
}

int main(int argc, char** argv) {
  int passed = 1;
  for (int k = 1; k < argc; k++) {
    FILE* file = fopen(argv[k], "rb");
    int width, height;
    if (!file || fscanf(file, "P5 %d %d 255", &width, &height) != 2 ||
        width < 1 || height < 1) {
      fprintf(stderr, "%s isn't an 8-bit binary PGM image\n", argv[k]);
      return 2;
    }
    fgetc(file);
    const size_t size = (size_t)width * height;
    uint8_t* image = malloc(size);
    if (fread(image, 1, size, file) != size) return 2;
    fclose(file);
    const char* name =
        strrchr(argv[k], '/') ? strrchr(argv[k], '/') + 1 : argv[k];
    for (int threads = 1; threads <= 4; threads += 3)
      for (int min = 16; min <= 22; min += 6)
        passed &= check(name, image, width, height, width, min, threads, 1);
    free(image);
  }
  if (argc > 1) return !passed;

  // Every remainder of the width by a tile and by a word, and cut-off tiles at
  // the bottom.
  static const int sizes[][2] = {{1280, 720}, {1281, 721},  {1283, 799},
                                 {1279, 802}, {1920, 1080}, {1311, 803}};
  for (size_t k = 0; k < sizeof sizes / sizeof sizes[0]; k++)
    for (int noise = 0; noise <= 24; noise += 8) {
      const int width = sizes[k][0], height = sizes[k][1],
                stride = width + (int)k;
      uint8_t *image = malloc((size_t)width * height),
              *padded = malloc((size_t)stride * height);
      draw(image, width, height, noise);
      memset(padded, 77, (size_t)stride * height);
      for (int y = 0; y < height; y++)
        memcpy(padded + (size_t)y * stride, image + (size_t)y * width,
               (size_t)width);
      char name[32];
      snprintf(name, sizeof name, "made up, noise %d", noise);
      for (int threads = 1; threads <= 4; threads += 3)
        passed &= check(name, padded, width, height, stride, 16, threads, 0) &&
                  hook_calls > 0;
      free(image), free(padded);
    }
  printf(passed ? "Passed\n" : "FAILED\n");
  return !passed;
}
