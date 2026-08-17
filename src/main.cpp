#include "tensor.h"
#include <iostream>
#include <vector>
#include <cmath>

int main() {
    std::cout << "==================================================" << std::endl;
    std::cout << "TensorForge: Training a Linear Model (AND Gate)" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 1. Prepare Training Data
    // Input X: 4 samples of 2 features each (AND gate inputs)
    std::vector<float> x_data = {
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    };
    auto X = Tensor::create({4, 2}, x_data, false);

    // Target Y: AND gate output
    std::vector<float> y_data = {
        0.0f,
        0.0f,
        0.0f,
        1.0f
    };
    auto Y = Tensor::create({4, 1}, y_data, false);

    // 2. Initialize Model Parameters (Weights W and Bias B)
    // W: [2, 1] weight vector
    auto W = Tensor::randn({2, 1}, true);
    // B: [4, 1] bias vector
    auto B = Tensor::create({4, 1}, 0.0f, true);

    // Helper tensors for mathematical operations
    auto neg_one = Tensor::create({4, 1}, -1.0f, false);
    auto mean_row = Tensor::create({1, 4}, 0.25f, false); // Multiplies [1,4]*[4,1] to sum & divide by 4

    float learning_rate = 0.1f;
    int epochs = 150;

    std::cout << "Initial parameters:" << std::endl;
    W->print("W");
    B->print("B");
    std::cout << "\nStarting training loop..." << std::endl;

    // 3. Training Loop
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        // Forward Pass: Y_pred = X * W + B
        auto Y_pred = X->matmul(W)->add(B);

        // Compute Loss (MSE): loss = mean((Y_pred - Y)^2)
        auto neg_Y = Y->mul(neg_one);
        auto diff = Y_pred->add(neg_Y);
        auto sq_diff = diff->mul(diff);
        auto loss = mean_row->matmul(sq_diff); // Result is [1, 1] scalar

        // Backward Pass: backpropagate gradients
        W->zero_grad();
        B->zero_grad();
        loss->backward();

        // Parameter Updates (Gradient Descent)
        for (int i = 0; i < W->size(); ++i) {
            W->data[i] -= learning_rate * W->grad[i];
        }
        for (int i = 0; i < B->size(); ++i) {
            B->data[i] -= learning_rate * B->grad[i];
        }

        // Print progress
        if (epoch == 1 || epoch % 25 == 0 || epoch == epochs) {
            std::cout << "Epoch " << epoch << " | Loss: " << loss->data[0] << std::endl;
        }
    }

    std::cout << "\nTraining completed successfully!" << std::endl;
    std::cout << "Final parameters:" << std::endl;
    W->print("W");
    B->print("B");

    // 4. Verify Final Predictions
    std::cout << "\nModel Predictions vs Targets:" << std::endl;
    auto final_pred = X->matmul(W)->add(B);
    for (int i = 0; i < 4; ++i) {
        std::cout << "Input: [" << x_data[i*2] << ", " << x_data[i*2+1] 
                  << "] | Pred: " << final_pred->data[i] 
                  << " (Target: " << y_data[i] << ")" << std::endl;
    }

    return 0;
}
