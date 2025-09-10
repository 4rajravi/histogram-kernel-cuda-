// All the pointer are already pointing to device locations
// Allocating memory is not needed.
#include <vector>
__global__ void reduction_kernel(const int* input, int* output, int length) {
  extern __shared__ int shared[];

  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x * 2 + tid;
  shared[tid] = 0;

  if (i < length) {
    shared[tid] = input[i];
    if (i + blockDim.x < length)
      shared[tid] += input[i + blockDim.x];
  }

  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      shared[tid] += shared[tid + stride];
    __syncthreads();
  }

  if (tid == 0)
    output[blockIdx.x] = shared[0];
};

void reduction_kernel_launcher_launcher(int* input, int length, int* output) {
  int threads = 256;
  int blocks = (length + threads * 2 - 1) / (threads * 2);
  int* temp_output;

  if (blocks > 1) {
    cudaMalloc(&temp_output, blocks * sizeof(int));
    reduction_kernel<<<blocks, threads, threads * sizeof(int)>>>(
        input, temp_output, length);
    reduction_kernel_launcher_launcher(temp_output, blocks, output);
    cudaFree(temp_output);
  } else {
    reduction_kernel<<<blocks, threads, threads * sizeof(int)>>>(input, output,
                                                                 length);
  }
};

__global__ void prefix_sum_kernel(const int* input, int* output, int length,
                                  int* blockSums) {
  extern __shared__ int temp[];
  int tid = threadIdx.x;
  int start = blockIdx.x * blockDim.x;

  if (start + tid < length) {
    temp[tid] = input[start + tid];
  } else {
    temp[tid] = 0;
  }
  __syncthreads();

  for (int offset = 1; offset < blockDim.x; offset <<= 1) {
    int val = 0;
    if (tid >= offset)
      val = temp[tid - offset];
    __syncthreads();
    temp[tid] += val;
    __syncthreads();
  }

  if (start + tid < length) {
    output[start + tid] = temp[tid];
  }

  if (tid == blockDim.x - 1 && blockSums != nullptr) {
    blockSums[blockIdx.x] = temp[tid];
  }
}
__global__ void add_block_sums_kernel(int* output, int length,
                                      const int* blockSums) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < length && blockIdx.x > 0) {
    output[idx] += blockSums[blockIdx.x - 1];
  }
};

void prefix_sum_kernel_launcher(const int* input, int length, int* output) {
  int threads = 1024;
  if (length < threads)
    threads = length;
  int blocks = (length + threads - 1) / threads;

  if (blocks == 1) {
    prefix_sum_kernel<<<blocks, threads, threads * sizeof(int)>>>(
        input, output, length, nullptr);
    return;
  }

  int* d_blockSums;
  cudaMalloc(&d_blockSums, blocks * sizeof(int));

  prefix_sum_kernel<<<blocks, threads, threads * sizeof(int)>>>(
      input, output, length, d_blockSums);

  int* d_scannedBlockSums;
  cudaMalloc(&d_scannedBlockSums, blocks * sizeof(int));
  prefix_sum_kernel_launcher(d_blockSums, blocks, d_scannedBlockSums);

  add_block_sums_kernel<<<blocks, threads>>>(output, length,
                                             d_scannedBlockSums);

  cudaFree(d_blockSums);
  cudaFree(d_scannedBlockSums);
};

__global__ void histogram_kernel(const int* input, int length, int* output,
                                 int nbins) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < length) {
    int bin = input[idx];
    if (bin >= 0 && bin < nbins) {
      atomicAdd(&output[bin], 1);
    }
  }
};

void histogram_kernel_launcher(const int* input, const int input_length,
                               int nbins, int* output) {

  cudaMemset(output, 0, nbins * sizeof(int));

  int threads = 256;
  int blocks = (input_length + threads - 1) / threads;

  histogram_kernel<<<blocks, threads>>>(input, input_length, output, nbins);
};

__global__ void convolution1D_kernel(const int* input, int length,
                                     const int* mask, int mask_length,
                                     int* output) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int radius = mask_length / 2;

  if (idx < length) {
    int sum = 0;
    for (int j = 0; j < mask_length; j++) {
      int input_idx = idx + j - radius;
      if (input_idx >= 0 && input_idx < length) {
        sum += input[input_idx] * mask[j];
      }
    }
    output[idx] = sum;
  }
};

void convolution1D_kernel_launcher(const int* input, const int length,
                                   const int* mask, const int mask_length,
                                   int* output) {
  int threads = 256;
  int blocks = (length + threads - 1) / threads;

  convolution1D_kernel<<<blocks, threads>>>(input, length, mask, mask_length,
                                            output);
};

__global__ void convolution2D_kernel(const int* input, int height, int width,
                                     const int* mask, int mask_height,
                                     int mask_width, int* output) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  int radius_y = mask_height / 2;
  int radius_x = mask_width / 2;

  if (row < height && col < width) {
    int sum = 0;
    for (int y = 0; y < mask_height; y++) {
      int in_row = row + y - radius_y;
      if (in_row >= 0 && in_row < height) {
        for (int x = 0; x < mask_width; x++) {
          int in_col = col + x - radius_x;
          if (in_col >= 0 && in_col < width) {
            sum += input[in_row * width + in_col] * mask[y * mask_width + x];
          }
        }
      }
    }
    output[row * width + col] = sum;
  }
};

void convolution2D_kernel_launcher(const int* input, const int height,
                                   const int width, const int* mask,
                                   const int mask_height, const int mask_width,
                                   int* output) {
  dim3 threads(16, 16);
  dim3 blocks((width + threads.x - 1) / threads.x,
              (height + threads.y - 1) / threads.y);

  convolution2D_kernel<<<blocks, threads>>>(input, height, width, mask,
                                            mask_height, mask_width, output);
};
