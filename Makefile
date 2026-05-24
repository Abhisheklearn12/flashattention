# Makefile — FlashAttention-1 from scratch
#
# Default target builds ./flash_attention_test, which runs a CPU reference
# vs. the GPU FA-1 kernel across several shapes and reports max-abs error.

NVCC      ?= nvcc
# RTX 3060 is Ampere (sm_86). Override on the command line for other GPUs:
#   make GPU_ARCH=sm_75
GPU_ARCH  ?= sm_86

NVCCFLAGS := -std=c++17 -O3 -arch=$(GPU_ARCH) --use_fast_math \
             -Xcompiler -Wall -Xcompiler -Wextra \
             -lineinfo

TARGET    := flash_attention_test
SRCS      := flash_attention.cu main.cu
OBJS      := $(SRCS:.cu=.o)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $^ -o $@

%.o: %.cu flash_attention.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)
