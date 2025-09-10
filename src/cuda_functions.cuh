#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include "kernel_launcher.h"

int cuda_reduction(const std::vector<int> input, double* time = nullptr) {
  int result = 0;
  int *d_input, *d_result;

  cudaMalloc(&d_input, input.size() * sizeof(int));
  cudaMalloc(&d_result, sizeof(int));
  cudaMemcpy(d_input, input.data(), input.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  using clock = std::chrono::system_clock;
  std::chrono::duration<double, std::milli> duration;
  auto start = clock::now();
  reduction_kernel_launcher_launcher(d_input, input.size(), d_result);
  cudaDeviceSynchronize();
  duration = clock::now() - start;
  if (time != nullptr)
    *time = duration.count();

  cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);

  cudaFree(d_input);
  cudaFree(d_result);

  return result;
}

std::vector<int> cuda_prefix_sum(const std::vector<int> input,
                                 double* time = nullptr) {
  std::vector<int> result(input.size(), 0);
  int *d_input, *d_result;

  cudaMalloc(&d_input, input.size() * sizeof(int));
  cudaMalloc(&d_result, result.size() * sizeof(int));
  cudaMemcpy(d_input, input.data(), input.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  using clock = std::chrono::system_clock;
  std::chrono::duration<double, std::milli> duration;
  auto start = clock::now();
  prefix_sum_kernel_launcher(d_input, input.size(), d_result);
  cudaDeviceSynchronize();
  duration = clock::now() - start;
  if (time != nullptr)
    *time = duration.count();

  cudaMemcpy(result.data(), d_result, result.size() * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaFree(d_input);
  cudaFree(d_result);

  return result;
}

std::vector<int> cuda_histogram(const std::vector<int> input, const int nbins,
                                double* time = nullptr) {
  using clock = std::chrono::system_clock;
  std::chrono::duration<double, std::milli> duration;

  std::vector<int> result(nbins);
  int *d_input, *d_result;
  cudaMalloc(&d_input, input.size() * sizeof(int));
  cudaMalloc(&d_result, result.size() * sizeof(int));

  cudaMemcpy(d_input, input.data(), input.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  auto start = clock::now();
  histogram_kernel_launcher(d_input, input.size(), nbins, d_result);
  cudaDeviceSynchronize();
  duration = clock::now() - start;
  if (time != nullptr)
    *time = duration.count();

  cudaMemcpy(result.data(), d_result, result.size() * sizeof(int),
             cudaMemcpyDeviceToHost);
  cudaFree(d_input);
  cudaFree(d_result);

  return result;
}

// You can change how the mask is stored

std::vector<int> cuda_Convolution1D(const std::vector<int> input,
                                    const std::vector<int> mask,
                                    double* time = nullptr) {
  std::vector<int> result(input.size(), 0);

  int *d_input, *d_mask, *d_result;
  cudaMalloc(&d_input, input.size() * sizeof(int));
  cudaMalloc(&d_mask, mask.size() * sizeof(int));
  cudaMalloc(&d_result, result.size() * sizeof(int));
  cudaMemcpy(d_input, input.data(), input.size() * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  using clock = std::chrono::system_clock;
  std::chrono::duration<double, std::milli> duration;
  auto start = clock::now();
  convolution1D_kernel_launcher(d_input, input.size(), d_mask, mask.size(),
                                d_result);
  cudaDeviceSynchronize();
  duration = clock::now() - start;
  if (time != nullptr)
    *time = duration.count();
  cudaMemcpy(result.data(), d_result, result.size() * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaFree(d_input);
  cudaFree(d_mask);
  cudaFree(d_result);

  return result;
}

std::vector<int> cuda_Convolution2D(const std::vector<int> input,
                                    const int input_height,
                                    const int input_width,
                                    const std::vector<int> mask,
                                    const int mask_height, const int mask_width,
                                    double* time = nullptr) {
  std::vector<int> result(input.size(), 0);

  int *d_input, *d_mask, *d_result;
  cudaMalloc(&d_input, input.size() * sizeof(int));
  cudaMalloc(&d_mask, mask.size() * sizeof(int));
  cudaMalloc(&d_result, result.size() * sizeof(int));
  cudaMemcpy(d_input, input.data(), input.size() * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(int),
             cudaMemcpyHostToDevice);

  using clock = std::chrono::system_clock;
  std::chrono::duration<double, std::milli> duration;
  auto start = clock::now();
  convolution2D_kernel_launcher(d_input, input_height, input_width, d_mask,
                                mask_height, mask_width, d_result);
  cudaDeviceSynchronize();
  duration = clock::now() - start;
  if (time != nullptr)
    *time = duration.count();

  cudaMemcpy(result.data(), d_result, result.size() * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaFree(d_input);
  cudaFree(d_mask);
  cudaFree(d_result);

  return result;
}