#include <gtest/gtest.h>
#include <chrono>
#include "cpu_functions.h"
#include "cuda_functions.cuh"

// Don't edit this file!!!
TEST(Reduction, Correctnes) {
  auto input = generate_Random_array(10000000);
  auto cpu_result = reduction(input);
  auto cuda_result = cuda_reduction(input);
  EXPECT_EQ(cpu_result, cuda_result);
}

TEST(Prefix_Sum, Correctnes) {
  auto input = generate_Random_array(10000000);
  auto cpu_result = prefix_sum(input);
  auto cuda_result = cuda_prefix_sum(input);
  EXPECT_EQ(cpu_result, cuda_result);
}

TEST(Histogram, Test) {
  const int nbins = 1000000;
  const int array_size = 100000000;
  double time;
  auto input = generate_Random_array(array_size, 0, nbins - 1);
  auto cpu_result = histogram(input, nbins);
  auto cuda_result = cuda_histogram(input, nbins, &time);
  EXPECT_EQ(cpu_result, cuda_result);
  EXPECT_LT(time, 80);
}

TEST(Convolution1D, Correctness) {
  auto input = generate_Random_array(1000000);
  auto mask = generate_Random_array(11);
  auto cpu_result = Convolution1D(input, mask);
  double time;
  auto cuda_result = cuda_Convolution1D(input, mask, &time);
  EXPECT_EQ(cpu_result, cuda_result);
}

TEST(Convolution1D, Performance) {
  auto input = generate_Random_array(100000000);
  auto mask = generate_Random_array(101);
  double time;
  auto cuda_result = cuda_Convolution1D(input, mask, &time);
  EXPECT_LT(time, 13);
}

TEST(Convolution2D, Correctness) {
  const int input_height = 1000;
  const int input_width = 1000;
  const int mask_height = 9;
  const int mask_width = 9;
  auto input = generate_Random_array(input_height * input_width);
  auto mask = generate_Random_array(mask_height * mask_width);
  auto cpu_result = Convolution2D(input, input_height, input_width, mask,
                                  mask_height, mask_width);
  auto cuda_result = cuda_Convolution2D(input, input_height, input_width, mask,
                                        mask_height, mask_width);
  EXPECT_EQ(cpu_result, cuda_result);
}

TEST(Convolution2D, Performance) {
  const int input_height = 10000;
  const int input_width = 10000;
  const int mask_height = 9;
  const int mask_width = 9;
  double time;
  auto input = generate_Random_array(input_height * input_width);
  auto mask = generate_Random_array(mask_height * mask_width);
  auto cuda_result = cuda_Convolution2D(input, input_height, input_width, mask,
                                        mask_height, mask_width, &time);
  EXPECT_LT(time, 11);
}