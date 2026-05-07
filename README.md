# CUDA 2D Convolution Implementation

A GPU-accelerated 2D convolution implementation using NVIDIA CUDA. This project implements an optimized convolution operation on NVIDIA GPUs with performance profiling and analysis.

## Overview

This project implements 2D image convolution using CUDA kernels running on NVIDIA GPUs. It demonstrates GPU programming concepts including:
- **Kernel design** for parallel 2D convolution operations
- **Memory management** between host and device
- **Padding strategies** (zero-padding implementation)
- **Performance profiling** using NVIDIA Nsight Compute
- **GPU optimization** techniques

## Project Structure

```
.
├── Assign1.ipynb                  # Jupyter notebook with implementation and execution
├── Assignment1.cu                 # CUDA kernel and host code
├── Report.pdf                     # Project analysis and results report
├── profiling_result_nsight.pdf   # NVIDIA Nsight Compute profiling report
├── output_profile.ncu-rep        # Raw profiling data (NVIDIA Nsight format)
├── Results Screenshots/           # Screenshots of execution results
└── README.md                       # This file
```

## Algorithm Details

### 2D Convolution Kernel
The implementation includes:
- **Parallel computation** across 2D thread blocks
- **Zero-padding** at boundaries for edge handling
- **Efficient memory access** patterns for GPU optimization

### Parameters
- `n`: Size of the input matrix (n × n)
- `m`: Size of the convolution mask/filter (m × m, odd values assumed)
- `input_file`: Path to input matrix file

## Features

- ✅ GPU-accelerated convolution using CUDA C/C++
- ✅ Efficient zero-padding implementation
- ✅ Host and device memory management
- ✅ Error checking for CUDA operations
- ✅ Performance profiling with Nsight Compute
- ✅ Interactive Jupyter notebook execution

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA compute capability (tested on T4)
- **CUDA Toolkit**: Version compatible with your system
- **Driver**: NVIDIA GPU driver supporting CUDA

## Usage

### Running the Code

The project is designed to run in a Jupyter notebook environment:

```bash
jupyter notebook Assign1.ipynb
```

Or execute the CUDA code directly:

```bash
nvcc Assignment1.cu -o convolution
./convolution <n> <m> input.txt
```

**Parameters:**
- `<n>`: Input matrix dimension (n × n)
- `<m>`: Mask/filter dimension (m × m)
- `input.txt`: File containing input matrix values

### Example Input Format

```
3.0
3.0
3.0
3.0
3.0
3.0
3.0
3.0
3.0
```

## Performance Analysis

The project includes comprehensive performance profiling:
- **Nsight Compute profiling report** - GPU utilization, memory bandwidth, and kernel efficiency metrics
- **Results screenshots** - Visual output and performance comparisons
- **Detailed report** - Analysis of optimization techniques and performance characteristics

## Key Implementation Details

### Memory Management
- Host-side allocation: Input matrix, mask, and output
- Device-side allocation: GPU memory for computation
- Proper error checking using `check_cuda_error()`

### Kernel Characteristics
- 2D thread block organization for spatial data
- Zero-padding boundary conditions
- Efficient memory access patterns

## Profiling & Optimization

The `output_profile.ncu-rep` file contains detailed profiling data captured with NVIDIA Nsight Compute, including:
- Kernel execution statistics
- Memory access patterns
- GPU utilization metrics
- Warp efficiency analysis

## Results

See `Results Screenshots/` folder for execution results and `profiling_result_nsight.pdf` for detailed performance metrics.

## Building from Source

To compile the CUDA code independently:

```bash
# Check CUDA installation
nvcc --version
nvidia-smi

# Compile the CUDA program
nvcc Assignment1.cu -o convolution
```

## Documentation

- `Report.pdf` - Comprehensive project report with algorithm explanation and results
- `profiling_result_nsight.pdf` - Detailed GPU profiling analysis

## Author Notes

This project demonstrates practical GPU programming techniques for image processing operations. The 2D convolution kernel is optimized for parallel execution with consideration for memory coalescence and thread synchronization.

## License

Educational project

---

**GPU Used**: NVIDIA T4  
**Implementation Language**: CUDA C/C++  
**Framework**: Jupyter Notebook
