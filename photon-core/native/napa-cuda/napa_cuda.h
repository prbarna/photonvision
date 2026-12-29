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

// Runs NAPA's tile threshold for densely sampled images on the GPU.

#pragma once

#include <string>

#include "napa_core.h"

/** The number of GPUs CUDA can use, or 0 if CUDA doesn't work. */
int NapaCudaDeviceCount();

/**
 * A napa_dense_threshold for napa_set_dense_threshold. It takes no context, and
 * any number of threads can call it at once. After a CUDA call fails, it leaves
 * the work to NAPA for good.
 */
int NapaCudaThreshold(void* context, const napa_dense_level* level);

/** What went wrong if a CUDA call failed, or an empty string. */
std::string NapaCudaError();
