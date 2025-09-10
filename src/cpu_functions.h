#pragma once
#include <iostream>
#include <random>
#include <string>
#include <vector>

std::vector<int> generate_Random_array(const int size, const int min = 0,
                                       const int max = 10) {
  std::random_device rd;   // obtain a random number from hardware
  std::mt19937 gen(rd());  // seed the generator
  std::uniform_int_distribution<> distr(min, max);
  std::vector<int> result(size);
  for (auto& element : result)
    element = distr(gen);
  return result;
}

template <typename T>
void print_vector(const std::vector<T>& input) {
  for (auto& element : input)
    std::cout << element << " ";
  std::cout << "\n";
}

template <typename T>
void print_vector(const std::vector<T>& input, const int width) {
  int counter = 0;
  for (auto& element : input) {
    std::cout << element << " ";
    counter++;
    if (counter == width) {
      counter = 0;
      std::cout << "\n";
    }
  }
  std::cout << "\n";
}

// CPU functions

int reduction(const std::vector<int>& input) {
  int result = 0;
  for (auto& element : input)
    result += element;
  return result;
}

std::vector<int> prefix_sum(const std::vector<int>& input) {
  std::vector<int> result(input.size(), 0);
  result[0] = input[0];
  for (int i = 1; i < input.size(); i++) {
    result[i] = result[i - 1] + input[i];
  }
  return result;
}

std::vector<int> histogram(const std::vector<int>& input, int nbins) {
  std::vector<int> result(nbins, 0);
  for (auto& element : input)
    result[element]++;
  return result;
}

std::vector<int> Convolution1D(const std::vector<int>& input,
                               const std::vector<int>& mask) {
  std::vector<int> result(input.size(), 0);
  for (int i = 0; i < input.size(); i++) {
    const int start = i - mask.size() / 2;
    for (int j = 0; j < mask.size(); j++) {
      const int index = start + j;
      if (index >= 0 && index < input.size())
        result[i] += input[index] * mask[j];
    }
  }
  return result;
}

std::vector<int> Convolution2D(const std::vector<int>& input,
                               const int input_height, const int input_width,
                               const std::vector<int>& mask,
                               const int mask_height, const int mask_width) {
  std::vector<int> result(input.size(), 0);

  for (int y = 0; y < input_height; y++) {
    const int start_y = y - mask_height / 2;
    for (int x = 0; x < input_width; x++) {
      const int start_x = x - mask_width / 2;

      for (int y2 = 0; y2 < mask_height; y2++) {
        const int index_y = start_y + y2;
        if (index_y >= 0 && index_y < input_height) {
          for (int x2 = 0; x2 < mask_width; x2++) {
            const int index_x = start_x + x2;
            if (index_x >= 0 && index_x < input_width) {
              result[y * input_width + x] +=
                  input[index_y * input_width + index_x] *
                  mask[y2 * mask_width + x2];
            }
          }
        }
      }
    }
  }
  return result;
}