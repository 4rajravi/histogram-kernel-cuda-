#pragma once

// The input and output are already pointers to device memory
// Allocating and copying data is not required in these functions

void reduction_kernel_launcher_launcher(int* input, int length, int* output);

void prefix_sum_kernel_launcher(const int* input, const int length,
                                int* output);

void histogram_kernel_launcher(const int* input, const int input_length,
                               int nbins, int* output);

void convolution1D_kernel_launcher(const int* input, const int length,
                                   const int* mask, const int mask_length,
                                   int* output);

void convolution2D_kernel_launcher(const int* input, const int height,
                                   const int width, const int* mask,
                                   const int mask_height, const int mask_width,
                                   int* output);
