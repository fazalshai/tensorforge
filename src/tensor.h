#ifndef TENSOR_H
#define TENSOR_H

#include <vector>
#include <memory>
#include <string>
#include <functional>
#include <iostream>

class Tensor : public std::enable_shared_from_this<Tensor> {
public:
    std::vector<int> shape;
    std::vector<float> data;
    std::vector<float> grad;

    // Autograd properties
    std::vector<std::shared_ptr<Tensor>> parents;
    std::string op;
    std::function<void()> backward_fn;
    bool requires_grad;

    // CUDA pointers (allocated if compiled with CUDA and running on GPU)
    float* data_cuda = nullptr;
    float* grad_cuda = nullptr;
    bool is_cuda = false;

    // Constructors
    Tensor(const std::vector<int>& shape, float fill_value = 0.0f, bool requires_grad = false);
    Tensor(const std::vector<int>& shape, const std::vector<float>& data, bool requires_grad = false);
    ~Tensor();

    // Helper builders
    static std::shared_ptr<Tensor> create(const std::vector<int>& shape, float fill_value = 0.0f, bool requires_grad = false);
    static std::shared_ptr<Tensor> create(const std::vector<int>& shape, const std::vector<float>& data, bool requires_grad = false);
    static std::shared_ptr<Tensor> randn(const std::vector<int>& shape, bool requires_grad = false);

    // Memory movements (placeholders for CUDA execution)
    void to_cuda();
    void to_cpu();
    void zero_grad();

    // Size helper
    int size() const;

    // Core arithmetic operations (supporting autograd tracking)
    std::shared_ptr<Tensor> add(std::shared_ptr<Tensor> other);
    std::shared_ptr<Tensor> mul(std::shared_ptr<Tensor> other);
    std::shared_ptr<Tensor> matmul(std::shared_ptr<Tensor> other);
    std::shared_ptr<Tensor> relu();

    // Autograd trigger
    void backward();

    // Display
    void print(const std::string& name = "Tensor") const;
};

// Operator overloads for clean PyTorch-like programming
std::shared_ptr<Tensor> operator+(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b);
std::shared_ptr<Tensor> operator*(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b);

#endif // TENSOR_H
