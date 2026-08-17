#ifndef AUTOGRAD_H
#define AUTOGRAD_H

#include <vector>
#include <memory>

class Tensor; // Forward declaration

// Sorts computation graph in topological order to run backpropagation
std::vector<std::shared_ptr<Tensor>> topological_sort(std::shared_ptr<Tensor> root);

#endif // AUTOGRAD_H
