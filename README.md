# TensorForge ⚙️

### Tiny PyTorch-like Autograd & CUDA Tensor Engine

TensorForge is a lightweight, high-performance tensor computation library and automatic differentiation (autograd) engine written from scratch in C++17 and NVIDIA CUDA. It replicates the core mechanics of PyTorch, utilizing a dynamic computation graph (DAG) structure to track mathematical operations and backpropagate derivatives automatically.

---

## 🏗️ System Architecture

```
        Forward Pass (Dynamic Graph Construction)
        ┌───────┐       ┌───────┐
        │   A   │       │   B   │
        └───┬───┘       └───┬───┘
            │               │
            └───────┬───────┘
                    ▼
                ┌───────┐
                │ A + B │  ◄── op: "add", parents: [A, B]
                └───┬───┘
                    ▼
                   ...
                    ▼
                ┌───────┐
                │ Loss  │  ◄── Must be a scalar [1]
                └───────┘

        Backward Pass (Topological Backpropagation)
                ┌───────┐
                │ Loss  │  ◄── grad = 1.0 (Seed)
                └───┬───┘
                    │  (Execute backward_fn closures)
                    ▼
                ┌───────┐
                │ A + B │  ◄── grad_a += grad_out, grad_b += grad_out
                └───┬───┘
            ┌───────┴───────┐
            ▼               ▼
        ┌───────┐       ┌───────┐
        │   A   │       │   B   │  ◄── Accumulate leaf node gradients
        └───────┘       └───────┘
```

---

## ⚡ Key Features

1. **Autograd DAG Engine:** Constructs dynamic evaluation nodes on the fly during calculations. Utilizes depth-first search (DFS) topological sorting to execute backward chain rules in correct reverse order.
2. **CUDA GPU Acceleration:** Incorporates native CUDA kernels executing parallel element-wise addition, multiplication, ReLU, and an optimized matrix multiplication (`matmul`) utilizing GPU shared-memory tiling.
3. **Graceful CPU Fallback:** Automatically detects compiler capabilities. If CUDA compiler (`nvcc`) is not present (such as on macOS), the engine builds in CPU-only mode while maintaining identical library APIs.

---

## 🚀 Getting Started

### 1. Requirements
* CMake (>= 3.18)
* C++17 compliant compiler (GCC, Clang, or MSVC)
* CUDA Toolkit (Optional, for GPU acceleration)

### 2. Building the Project
Clone the repository and run CMake:
```bash
mkdir build
cd build
cmake ..
make
```

### 3. Run the Demonstration
Launch the compiled binary:
```bash
./tensorforge
```

---

## 📊 AND Gate Training Loop Demo

The default `src/main.cpp` executes a training loop fitting a linear model to solve the logical **AND gate** problem. It implements a forward matmul, calculates MSE loss, backpropagates gradients, and updates weights using Stochastic Gradient Descent (SGD):

```cpp
// Forward Pass
auto Y_pred = X->matmul(W)->add(B);

// MSE Loss
auto neg_Y = Y->mul(neg_one);
auto diff = Y_pred->add(neg_Y);
auto sq_diff = diff->mul(diff);
auto loss = mean_row->matmul(sq_diff); // Scalar [1, 1]

// Backpropagation
loss->backward();
```
