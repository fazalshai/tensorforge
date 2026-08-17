#include "tensor.h"
#include "autograd.h"
#include <random>
#include <cmath>
#include <iomanip>
#include <cassert>
#include <iostream>

#ifdef TENSORFORGE_USE_CUDA
#include <cuda_runtime.h>
// Forward declarations of CUDA kernel wrappers
extern "C" void cuda_tensor_add(const float* a, const float* b, float* c, int size);
extern "C" void cuda_tensor_mul(const float* a, const float* b, float* c, int size);
extern "C" void cuda_tensor_relu(const float* a, float* b, int size);
extern "C" void cuda_tensor_matmul(const float* a, const float* b, float* c, int m, int n, int k);
#endif

// Constructor (fill value)
Tensor::Tensor(const std::vector<int>& shape, float fill_value, bool requires_grad)
    : shape(shape), requires_grad(requires_grad) {
    int total_size = size();
    data.assign(total_size, fill_value);
    if (requires_grad) {
        grad.assign(total_size, 0.0f);
    }
}

// Constructor (custom data)
Tensor::Tensor(const std::vector<int>& shape, const std::vector<float>& data, bool requires_grad)
    : shape(shape), data(data), requires_grad(requires_grad) {
    assert(data.size() == (size_t)size() && "Initial data size does not match tensor shape.");
    if (requires_grad) {
        grad.assign(size(), 0.0f);
    }
}

Tensor::~Tensor() {
#ifdef TENSORFORGE_USE_CUDA
    if (data_cuda) cudaFree(data_cuda);
    if (grad_cuda) cudaFree(grad_cuda);
#endif
}

std::shared_ptr<Tensor> Tensor::create(const std::vector<int>& shape, float fill_value, bool requires_grad) {
    return std::make_shared<Tensor>(shape, fill_value, requires_grad);
}

std::shared_ptr<Tensor> Tensor::create(const std::vector<int>& shape, const std::vector<float>& data, bool requires_grad) {
    return std::make_shared<Tensor>(shape, data, requires_grad);
}

std::shared_ptr<Tensor> Tensor::randn(const std::vector<int>& shape, bool requires_grad) {
    int total_size = 1;
    for (int dim : shape) total_size *= dim;

    std::random_device rd;
    std::mt19937 generator(rd());
    std::normal_distribution<float> distribution(0.0f, 1.0f);

    std::vector<float> rdata(total_size);
    for (int i = 0; i < total_size; ++i) {
        rdata[i] = distribution(generator);
    }
    return std::make_shared<Tensor>(shape, rdata, requires_grad);
}

int Tensor::size() const {
    if (shape.empty()) return 0;
    int total = 1;
    for (int s : shape) total *= s;
    return total;
}

void Tensor::to_cuda() {
#ifdef TENSORFORGE_USE_CUDA
    if (is_cuda) return;
    int bytes = size() * sizeof(float);
    
    cudaMalloc(&data_cuda, bytes);
    cudaMemcpy(data_cuda, data.data(), bytes, cudaMemcpyHostToDevice);

    if (requires_grad) {
        cudaMalloc(&grad_cuda, bytes);
        cudaMemcpy(grad_cuda, grad.data(), bytes, cudaMemcpyHostToDevice);
    }
    is_cuda = true;
#else
    std::cout << "[TensorForge Warning] Compiled in CPU-only mode. ignoring to_cuda()." << std::endl;
#endif
}

void Tensor::to_cpu() {
#ifdef TENSORFORGE_USE_CUDA
    if (!is_cuda) return;
    int bytes = size() * sizeof(float);

    cudaMemcpy(data.data(), data_cuda, bytes, cudaMemcpyDeviceToHost);
    if (requires_grad && grad_cuda) {
        cudaMemcpy(grad.data(), grad_cuda, bytes, cudaMemcpyDeviceToHost);
    }

    if (data_cuda) { cudaFree(data_cuda); data_cuda = nullptr; }
    if (grad_cuda) { cudaFree(grad_cuda); grad_cuda = nullptr; }
    is_cuda = false;
#endif
}

void Tensor::zero_grad() {
    std::fill(grad.begin(), grad.end(), 0.0f);
#ifdef TENSORFORGE_USE_CUDA
    if (is_cuda && grad_cuda) {
        cudaMemset(grad_cuda, 0, size() * sizeof(float));
    }
#endif
}

// 1. Element-wise ADD
std::shared_ptr<Tensor> Tensor::add(std::shared_ptr<Tensor> other) {
    assert(shape == other->shape && "Shape mismatch in Add operation.");
    int len = size();
    std::vector<float> res_data(len);

    bool any_cuda = is_cuda || other->is_cuda;
    bool out_requires_grad = requires_grad || other->requires_grad;

    auto out = std::make_shared<Tensor>(shape, 0.0f, out_requires_grad);

#ifdef TENSORFORGE_USE_CUDA
    if (any_cuda) {
        this->to_cuda();
        other->to_cuda();
        out->to_cuda();
        cuda_tensor_add(this->data_cuda, other->data_cuda, out->data_cuda, len);
    } else {
        for (int i = 0; i < len; ++i) res_data[i] = data[i] + other->data[i];
        out->data = res_data;
    }
#else
    for (int i = 0; i < len; ++i) res_data[i] = data[i] + other->data[i];
    out->data = res_data;
#endif

    if (out_requires_grad) {
        out->op = "add";
        out->parents = { shared_from_this(), other };
        auto self_weak = std::weak_ptr<Tensor>(shared_from_this());
        auto other_weak = std::weak_ptr<Tensor>(other);
        auto out_weak = std::weak_ptr<Tensor>(out);

        out->backward_fn = [self_weak, other_weak, out_weak]() {
            auto self = self_weak.lock();
            auto other_node = other_weak.lock();
            auto output = out_weak.lock();
            if (!output) return;

            // In CUDA mode, accumulate gradients in CPU memory first, sync later during optimizer steps
            if (output->is_cuda) {
                output->to_cpu();
            }

            if (self && self->requires_grad) {
                if (self->is_cuda) self->to_cpu();
                for (int i = 0; i < self->size(); ++i) self->grad[i] += output->grad[i];
            }
            if (other_node && other_node->requires_grad) {
                if (other_node->is_cuda) other_node->to_cpu();
                for (int i = 0; i < other_node->size(); ++i) other_node->grad[i] += output->grad[i];
            }
        };
    }

    return out;
}

// 2. Element-wise MUL
std::shared_ptr<Tensor> Tensor::mul(std::shared_ptr<Tensor> other) {
    assert(shape == other->shape && "Shape mismatch in Mul operation.");
    int len = size();
    std::vector<float> res_data(len);

    bool any_cuda = is_cuda || other->is_cuda;
    bool out_requires_grad = requires_grad || other->requires_grad;

    auto out = std::make_shared<Tensor>(shape, 0.0f, out_requires_grad);

#ifdef TENSORFORGE_USE_CUDA
    if (any_cuda) {
        this->to_cuda();
        other->to_cuda();
        out->to_cuda();
        cuda_tensor_mul(this->data_cuda, other->data_cuda, out->data_cuda, len);
    } else {
        for (int i = 0; i < len; ++i) res_data[i] = data[i] * other->data[i];
        out->data = res_data;
    }
#else
    for (int i = 0; i < len; ++i) res_data[i] = data[i] * other->data[i];
    out->data = res_data;
#endif

    if (out_requires_grad) {
        out->op = "mul";
        out->parents = { shared_from_this(), other };
        auto self_weak = std::weak_ptr<Tensor>(shared_from_this());
        auto other_weak = std::weak_ptr<Tensor>(other);
        auto out_weak = std::weak_ptr<Tensor>(out);

        out->backward_fn = [self_weak, other_weak, out_weak]() {
            auto self = self_weak.lock();
            auto other_node = other_weak.lock();
            auto output = out_weak.lock();
            if (!output) return;

            if (output->is_cuda) output->to_cpu();
            if (self && self->requires_grad) {
                if (self->is_cuda) self->to_cpu();
                if (other_node->is_cuda) other_node->to_cpu();
                for (int i = 0; i < self->size(); ++i) {
                    self->grad[i] += output->grad[i] * other_node->data[i];
                }
            }
            if (other_node && other_node->requires_grad) {
                if (other_node->is_cuda) other_node->to_cpu();
                if (self->is_cuda) self->to_cpu();
                for (int i = 0; i < other_node->size(); ++i) {
                    other_node->grad[i] += output->grad[i] * self->data[i];
                }
            }
        };
    }

    return out;
}

// 3. Matrix Multiplication
std::shared_ptr<Tensor> Tensor::matmul(std::shared_ptr<Tensor> other) {
    assert(shape.size() == 2 && other->shape.size() == 2 && "MatMul supports 2D tensors only.");
    assert(shape[1] == other->shape[0] && "Dimension mismatch for Matrix Multiplication.");

    int m = shape[0];
    int k = shape[1];
    int n = other->shape[1];

    auto out = std::make_shared<Tensor>(std::vector<int>{m, n}, 0.0f, requires_grad || other->requires_grad);

    bool any_cuda = is_cuda || other->is_cuda;

#ifdef TENSORFORGE_USE_CUDA
    if (any_cuda) {
        this->to_cuda();
        other->to_cuda();
        out->to_cuda();
        cuda_tensor_matmul(this->data_cuda, other->data_cuda, out->data_cuda, m, n, k);
    } else {
        std::vector<float> res_data(m * n, 0.0f);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (int p = 0; p < k; ++p) {
                    sum += data[i * k + p] * other->data[p * n + j];
                }
                res_data[i * n + j] = sum;
            }
        }
        out->data = res_data;
    }
#else
    std::vector<float> res_data(m * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += data[i * k + p] * other->data[p * n + j];
            }
            res_data[i * n + j] = sum;
        }
    }
    out->data = res_data;
#endif

    if (requires_grad || other->requires_grad) {
        out->op = "matmul";
        out->parents = { shared_from_this(), other };
        auto self_weak = std::weak_ptr<Tensor>(shared_from_this());
        auto other_weak = std::weak_ptr<Tensor>(other);
        auto out_weak = std::weak_ptr<Tensor>(out);

        out->backward_fn = [self_weak, other_weak, out_weak, m, n, k]() {
            auto self = self_weak.lock();
            auto other_node = other_weak.lock();
            auto output = out_weak.lock();
            if (!output) return;

            if (output->is_cuda) output->to_cpu();
            if (self && self->requires_grad) {
                if (self->is_cuda) self->to_cpu();
                if (other_node->is_cuda) other_node->to_cpu();
                // grad_a = grad_c * b^T (dim: [m,k] = [m,n] * [n,k])
                for (int i = 0; i < m; ++i) {
                    for (int p = 0; p < k; ++p) {
                        float sum = 0.0f;
                        for (int j = 0; j < n; ++j) {
                            sum += output->grad[i * n + j] * other_node->data[p * n + j]; // other_node is [k, n], transpose is [n, k] -> element [p, j] is [p*n + j]
                        }
                        self->grad[i * k + p] += sum;
                    }
                }
            }
            if (other_node && other_node->requires_grad) {
                if (other_node->is_cuda) other_node->to_cpu();
                if (self->is_cuda) self->to_cpu();
                // grad_b = a^T * grad_c (dim: [k,n] = [k,m] * [m,n])
                for (int p = 0; p < k; ++p) {
                    for (int j = 0; j < n; ++j) {
                        float sum = 0.0f;
                        for (int i = 0; i < m; ++i) {
                            sum += self->data[i * k + p] * output->grad[i * n + j]; // self is [m, k], transpose is [k, m] -> element [i, p] is [i*k + p]
                        }
                        other_node->grad[p * n + j] += sum;
                    }
                }
            }
        };
    }

    return out;
}

// 4. Non-linear Activation ReLU
std::shared_ptr<Tensor> Tensor::relu() {
    int len = size();
    auto out = std::make_shared<Tensor>(shape, 0.0f, requires_grad);

#ifdef TENSORFORGE_USE_CUDA
    if (is_cuda) {
        this->to_cuda();
        out->to_cuda();
        cuda_tensor_relu(this->data_cuda, out->data_cuda, len);
    } else {
        std::vector<float> res_data(len);
        for (int i = 0; i < len; ++i) res_data[i] = std::max(0.0f, data[i]);
        out->data = res_data;
    }
#else
    std::vector<float> res_data(len);
    for (int i = 0; i < len; ++i) res_data[i] = std::max(0.0f, data[i]);
    out->data = res_data;
#endif

    if (requires_grad) {
        out->op = "relu";
        out->parents = { shared_from_this() };
        auto self_weak = std::weak_ptr<Tensor>(shared_from_this());
        auto out_weak = std::weak_ptr<Tensor>(out);

        out->backward_fn = [self_weak, out_weak]() {
            auto self = self_weak.lock();
            auto output = out_weak.lock();
            if (!output) return;

            if (output->is_cuda) output->to_cpu();
            if (self && self->requires_grad) {
                if (self->is_cuda) self->to_cpu();
                for (int i = 0; i < self->size(); ++i) {
                    self->grad[i] += self->data[i] > 0.0f ? output->grad[i] : 0.0f;
                }
            }
        };
    }

    return out;
}

// Autograd Trigger
void Tensor::backward() {
    assert(requires_grad && "Cannot run backward on a tensor that does not require gradients.");
    assert(shape == std::vector<int>{1} || size() == 1 && "Autograd can only trigger backward from a scalar.");

    // Initialize gradient of final output node to 1.0
    grad[0] = 1.0f;

    // Retrieve topologically sorted computation graph
    std::vector<std::shared_ptr<Tensor>> topo = topological_sort(shared_from_this());

    // Backpropagate in reverse topological order
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        if ((*it)->backward_fn) {
            (*it)->backward_fn();
        }
    }

    // Move updated gradients back to GPU if running in CUDA mode
#ifdef TENSORFORGE_USE_CUDA
    for (auto& node : topo) {
        if (node->is_cuda && node->requires_grad && node->grad_cuda) {
            cudaMemcpy(node->grad_cuda, node->grad.data(), node->size() * sizeof(float), cudaMemcpyHostToDevice);
        }
    }
#endif
}

void Tensor::print(const std::string& name) const {
    std::cout << name << " (shape: [";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i] << (i + 1 < shape.size() ? ", " : "");
    }
    std::cout << "], cuda: " << (is_cuda ? "YES" : "NO") << ")" << std::endl;

    std::cout << "  data: [";
    int print_len = std::min(size(), 10);
    for (int i = 0; i < print_len; ++i) {
        std::cout << std::fixed << std::setprecision(4) << data[i] << (i + 1 < print_len ? ", " : "");
    }
    if (size() > 10) std::cout << "...";
    std::cout << "]" << std::endl;

    if (requires_grad) {
        std::cout << "  grad: [";
        for (int i = 0; i < print_len; ++i) {
            std::cout << std::fixed << std::setprecision(4) << grad[i] << (i + 1 < print_len ? ", " : "");
        }
        if (size() > 10) std::cout << "...";
        std::cout << "]" << std::endl;
    }
}

// Global Operator overrides
std::shared_ptr<Tensor> operator+(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return a->add(b);
}

std::shared_ptr<Tensor> operator*(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return a->mul(b);
}
