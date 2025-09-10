

The goal of the second assignment is to write CUDA versions for some common algorithms. 

The functions in ```kernel_launcher.cu``` need to be implemented. The functions get called with arguments pointing to device memory. Memory allocation and copying from host to device or vice versa is not necessarry. 

## Histogram 

Histogram calculates how often a value appears in an array. The function ```histogram_kernel_launcher``` needs to be implemented. These are the arguments of the function:

- ```int* input```: Pointer to the input array in device memory
- ```int input_length```: Lenght of the input array
- ```int* output```: Pointer to the output array in device memory with the size of ```nbins```
- ```int nbins```: Total number of values that can appear in the input array. The input values range from ```0``` to ```nbins```


## Convolution1D 

In a convolution the weighted sum of a collection of neighboring input elements is calculated. The weights used are defined in a mask array. The individual element can be calculated in the following way.

$y_i=\sum_{j=-M/2}^{M/2} (x_{i+j} \cdot m_{M/2+j})$

Where $y$ is the output, $x$ is the input, $m$ is the mask and $M$ is the lenght of the mask, it should be an odd number. At the boundaries $x_{i+j}$ is outside of the array. For these cases we assume it is $0$.

The function ```convolution1D_kernel_launcher``` needs to be implemented. These are the arguments of the function:

- ```int* input```: Pointer to the input array in device memory
- ```int length```: Lenght of the input array
- ```int* mask```: Pointer to the mask array in device memory
- ```int mask_length```: Length of the mask array
- ```int *output```: Array where the output should be stored

## Convolution2D 
2D Convolutions are typically used in image processing to apply filters, like the Sobel Filter for edge detection. 

The function ```convolution2D_kernel_launcher``` needs to be implemented. The inputs are similiar to the one of the 1d convolution. Instead of a one dimensional lenght argument, now a height and a width argument is provided for the dimesions of the input and the mask.

## Reduction 

Reduction Sum calculates the sum of an array. It is calculated in the following way:

$y=\sum_{j=0}^{X} x_{j}$

Where $X$ is the size of the input array $x$.

The function ```reduction_kernel_launcher_launcher``` needs to be implemented. These are the arguments of the function:

- ```int* input```: Pointer to the input array in device memory
- ```int length```: Lenght of the input array
- ```int* output```: Pointer to a device variable, where the result should be stored


## Prefix Sum (Scan) 

In Prefix sum, the sum in an array of all the previous elements is calcuated. The value of the i'th element can be calculated in  the following way.

$y_i=\sum_{j=0}^{i} x_{j}$

The function ```prefix_sum_kernel_launcher``` needs to be implemented. These are the arguments of the function:

- ```int* input```: Pointer to the input array in device memory
- ```int length```: Lenght of the input/output array
- ```int* output```: Pointer to a device array, where the result should be stored

