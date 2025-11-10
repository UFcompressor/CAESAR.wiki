GPU version for it otherwise
bool tensors_equal(const torch::Tensor& a_in, const torch::Tensor& b_in, const std::string& name, float tolerance = 1e-6) {
    auto device = a_in.device();
    torch::Tensor a = a_in.to(device).contiguous();
    torch::Tensor b = b_in.to(device).contiguous();

    if (!a.sizes().equals(b.sizes())) {
        std::cerr << "BAD " << name << " shape mismatch: "
                  << a.sizes() << " vs " << b.sizes() << std::endl;
        return false;
    }

    torch::Tensor diff = (a.to(torch::kFloat32) - b.to(torch::kFloat32)).abs();
    float max_diff = diff.max().item<float>();
    if (max_diff > tolerance) {
        std::cerr << "BAD " << name << " values differ (max diff: " << max_diff << ")" << std::endl;
        return false;
    }

    std::cout << "GOOD " << name << " match (max diff: " << max_diff << ")" << std::endl;
    return true;
}
