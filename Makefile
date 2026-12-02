NVCC ?= nvcc
NVCC_FLAGS ?= -O2 -std=c++17 -lineinfo
TARGET = parallel_sort
SOURCE = src/parallel_sort.cu

.PHONY: all clean run
all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) $(SOURCE) -o $(TARGET)

run: $(TARGET)
	mkdir -p artifacts
	./$(TARGET) --n 1048576 --seed 42 --output artifacts/sort_results.csv

clean:
	rm -f $(TARGET)
