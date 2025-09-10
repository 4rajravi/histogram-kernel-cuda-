#include "cpu_functions.h"
#include "cuda_functions.cuh"

int main() {

  // How to use convolution1d
  std::cout << "=============Convolution1D=============\n";
  // Generate input with only ones
  auto input = generate_Random_array(10, 1, 1);
  auto mask = generate_Random_array(3, 1, 1);
  auto cpu_result = Convolution1D(input, mask);
  auto cuda_result = Convolution1D(mask, input);

  std::cout << "Input:\n";
  print_vector(input);
  std::cout << "Mask:\n";
  print_vector(mask);
  std::cout << "Result:\n";
  print_vector(cpu_result);

  // How to use convolution2d
  std::cout << "=============Convolution2D=============\n";
  const int input_height = 4;
  const int input_width = 4;
  const int mask_height = 3;
  const int mask_width = 3;
  double time;

  input = generate_Random_array(input_height * input_width, 1, 1);
  mask = generate_Random_array(mask_height * mask_width, 1, 1);
  cpu_result = Convolution2D(input, input_height, input_width, mask,
                             mask_height, mask_width);

  cuda_result = cuda_Convolution2D(input, input_height, input_width, mask,
                                   mask_height, mask_width, &time);

  std::cout << "Input:\n";
  print_vector(input, input_width);
  std::cout << "Mask:\n";
  print_vector(mask, mask_width);
  std::cout << "Result:\n";
  print_vector(cpu_result, input_width);

  // How to use histogram
  std::cout << "=============Histogram=============\n";
  const int nbins = 10;
  input = generate_Random_array(10, 0, nbins - 1);

  cpu_result = histogram(input, nbins);
  cuda_result = cuda_histogram(input, nbins);
  std::cout << "Input:\n";
  print_vector(input);
  std::cout << "Result:\n";
  print_vector(cpu_result);
  //print_vector(cuda_result);
}