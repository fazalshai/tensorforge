#include "autograd.h"
#include "tensor.h"
#include <unordered_set>

static void build_topo(std::shared_ptr<Tensor> node, std::unordered_set<Tensor*>& visited, std::vector<std::shared_ptr<Tensor>>& topo) {
    if (visited.find(node.get()) == visited.end()) {
        visited.insert(node.get());
        for (const auto& parent : node->parents) {
            if (parent) {
                build_topo(parent, visited, topo);
            }
        }
        topo.push_back(node);
    }
}

std::vector<std::shared_ptr<Tensor>> topological_sort(std::shared_ptr<Tensor> root) {
    std::vector<std::shared_ptr<Tensor>> topo;
    std::unordered_set<Tensor*> visited;
    build_topo(root, visited, topo);
    return topo;
}
