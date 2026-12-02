#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t error = (call);                                        \
    if (error != cudaSuccess) {                                              \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "   \
                << cudaGetErrorString(error) << std::endl;                   \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

__global__ void bitonicSortStep(long long* data, unsigned int j,
                                unsigned int k, unsigned int count) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;

  const unsigned int partner = i ^ j;
  if (partner <= i || partner >= count) return;

  const bool ascending = ((i & k) == 0);
  const long long first = data[i];
  const long long second = data[partner];

  if ((ascending && first > second) || (!ascending && first < second)) {
    data[i] = second;
    data[partner] = first;
  }
}

unsigned int nextPowerOfTwo(unsigned int value) {
  unsigned int result = 1;
  while (result < value) result <<= 1;
  return result;
}

std::vector<long long> generateInput(std::size_t count, unsigned int seed) {
  std::mt19937 generator(seed);
  std::uniform_int_distribution<long long> distribution(-1000000, 1000000);
  std::vector<long long> values(count);
  for (long long& value : values) value = distribution(generator);
  return values;
}

void writeCsv(const std::string& path,
              const std::vector<long long>& input,
              const std::vector<long long>& sorted) {
  std::ofstream output(path);
  if (!output) throw std::runtime_error("Could not open output CSV: " + path);

  output << "index,input_value,sorted_value\n";
  for (std::size_t i = 0; i < input.size(); ++i) {
    output << i << ',' << input[i] << ',' << sorted[i] << '\n';
  }
}

int main(int argc, char* argv[]) {
  std::size_t count = 1U << 20;
  unsigned int seed = 42;
  std::string outputPath = "artifacts/sort_results.csv";

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--help") {
      std::cout << "Usage: ./parallel_sort [--n ELEMENTS] [--seed NUMBER] "
                   "[--output FILE.csv]\n";
      return EXIT_SUCCESS;
    } else if (argument == "--n" && i + 1 < argc) {
      count = std::stoull(argv[++i]);
    } else if (argument == "--seed" && i + 1 < argc) {
      seed = static_cast<unsigned int>(std::stoul(argv[++i]));
    } else if (argument == "--output" && i + 1 < argc) {
      outputPath = argv[++i];
    } else {
      std::cerr << "Unknown or incomplete argument: " << argument << '\n';
      return EXIT_FAILURE;
    }
  }

  if (count == 0 || count > (1U << 30)) {
    std::cerr << "Choose --n between 1 and 2^30.\n";
    return EXIT_FAILURE;
  }

  try {
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
      std::cerr << "No CUDA-capable GPU was detected.\n";
      return EXIT_FAILURE;
    }

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    std::cout << "GPU: " << properties.name << '\n';

    const std::vector<long long> input = generateInput(count, seed);
    std::vector<long long> cpuSorted = input;
    const auto cpuStart = std::chrono::steady_clock::now();
    std::sort(cpuSorted.begin(), cpuSorted.end());
    const auto cpuEnd = std::chrono::steady_clock::now();
    const double cpuMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    const unsigned int paddedCount =
        nextPowerOfTwo(static_cast<unsigned int>(count));
    std::vector<long long> padded(paddedCount, LLONG_MAX);
    std::copy(input.begin(), input.end(), padded.begin());

    long long* deviceData = nullptr;
    CUDA_CHECK(cudaMalloc(&deviceData, paddedCount * sizeof(long long)));
    CUDA_CHECK(cudaMemcpy(deviceData, padded.data(),
                          paddedCount * sizeof(long long),
                          cudaMemcpyHostToDevice));

    constexpr unsigned int threadsPerBlock = 256;
    const unsigned int blocks =
        (paddedCount + threadsPerBlock - 1) / threadsPerBlock;

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto gpuStart = std::chrono::steady_clock::now();

    for (unsigned int k = 2; k <= paddedCount; k <<= 1) {
      for (unsigned int j = k >> 1; j > 0; j >>= 1) {
        bitonicSortStep<<<blocks, threadsPerBlock>>>(
            deviceData, j, k, paddedCount);
        CUDA_CHECK(cudaGetLastError());
      }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto gpuEnd = std::chrono::steady_clock::now();
    const double gpuMs =
        std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();

    std::vector<long long> gpuPadded(paddedCount);
    CUDA_CHECK(cudaMemcpy(gpuPadded.data(), deviceData,
                          paddedCount * sizeof(long long),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(deviceData));

    std::vector<long long> gpuSorted(gpuPadded.begin(),
                                     gpuPadded.begin() + count);
    const bool correct = (gpuSorted == cpuSorted);

    std::cout << "Elements: " << count << '\n'
              << "Padded elements: " << paddedCount << '\n'
              << std::fixed << std::setprecision(3)
              << "CPU std::sort time (ms): " << cpuMs << '\n'
              << "GPU bitonic sort time (ms): " << gpuMs << '\n'
              << "CPU/GPU time ratio: "
              << (gpuMs > 0.0 ? cpuMs / gpuMs : 0.0) << '\n'
              << "Correctness check: " << (correct ? "PASS" : "FAIL")
              << '\n';

    writeCsv(outputPath, input, gpuSorted);
    std::cout << "CSV written to: " << outputPath << '\n';
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
