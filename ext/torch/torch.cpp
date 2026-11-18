#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <torch/csrc/jit/serialization/import_read.h>
#include <torch/csrc/jit/serialization/pickle.h>

#include <caffe2/serialize/in_memory_adapter.h>

#include <rice/rice.hpp>
#include <rice/stl.hpp>

#include "torch_functions.h"
#include "templates.h"
#include "utils.h"

template<typename T>
torch::Tensor make_tensor(Rice::Array a, const std::vector<int64_t>& size, const torch::TensorOptions& options) {
  torch::Tensor tensor = torch::empty(size, options);
  if (a.size() != tensor.numel()) {
    throw std::runtime_error("make_tensor: size mismatch");
  }
  T* data_ptr = tensor.data_ptr<T>();
  for (long i = 0; i < a.size(); i++) {
    data_ptr[i] = Rice::detail::From_Ruby<T>().convert(a[i].value());
  }
  return tensor;
}

void init_torch(Rice::Module& m) {
  Rice::detail::Registries::instance.handlers.set([]() {
    try {
      throw;
    } catch (const torch::Error& ex) {
      handle_global_error(ex);
    }
  });
  add_torch_functions(m);
  m.define_singleton_function(
      "grad_enabled?",
      []() {
        return torch::GradMode::is_enabled();
      })
    .define_singleton_function(
      "_set_grad_enabled",
      [](bool enabled) {
        torch::GradMode::set_enabled(enabled);
      })
    .define_singleton_function(
      "manual_seed",
      [](uint64_t seed) {
        return torch::manual_seed(seed);
      })
    // config
    .define_singleton_function(
      "show_config",
      []() {
        return torch::show_config();
      })
    .define_singleton_function(
      "parallel_info",
      []() {
        return torch::get_parallel_info();
      })
    // begin operations
    .define_singleton_function(
      "_save",
      [](const torch::IValue& value) {
        auto v = torch::pickle_save(value);
        return Rice::Object(Rice::detail::protect(rb_str_new, v.data(), v.size()));
      })
    .define_singleton_function(
      "_load",
      [](const std::string& filename) {
        // https://github.com/pytorch/pytorch/issues/20356#issuecomment-567663701
        std::ifstream input(filename, std::ios::binary);
        std::vector<char> bytes(
            (std::istreambuf_iterator<char>(input)),
            (std::istreambuf_iterator<char>()));
        input.close();
        return torch::pickle_load(bytes);
      })
    .define_singleton_function(
      "_load_with_device",
      [](const std::string &filename, const std::string &device_str) {
        std::ifstream input(filename, std::ios::binary);
        std::vector<char> bytes(
            (std::istreambuf_iterator<char>(input)),
            (std::istreambuf_iterator<char>()));
        input.close();

        auto device = c10::Device(device_str);
        auto reader = std::make_shared<caffe2::serialize::MemoryReadAdapter>(
            bytes.data(),
            static_cast<off_t>(bytes.size()));
        caffe2::serialize::PyTorchStreamReader stream_reader(reader);

        return torch::jit::readArchiveAndTensors(
            "data",
            /*pickle_prefix=*/"",
            /*tensor_prefix=*/"",
            /*type_resolver=*/std::nullopt,
            /*obj_loader=*/std::nullopt,
            /*device=*/device,
            stream_reader);
      })
    .define_singleton_function(
      "_from_blob",
      [](Rice::String s, const std::vector<int64_t>& size, const torch::TensorOptions& options) {
        void *data = const_cast<char *>(s.c_str());
        return torch::from_blob(data, size, options);
      })
    .define_singleton_function(
      "_tensor",
      [](Rice::Array a, const std::vector<int64_t>& size, const torch::TensorOptions& options) {
        auto dtype = options.dtype();
        if (dtype == torch::kByte) {
          return make_tensor<uint8_t>(a, size, options);
        } else if (dtype == torch::kChar) {
          return make_tensor<int8_t>(a, size, options);
        } else if (dtype == torch::kShort) {
          return make_tensor<int16_t>(a, size, options);
        } else if (dtype == torch::kInt) {
          return make_tensor<int32_t>(a, size, options);
        } else if (dtype == torch::kLong) {
          return make_tensor<int64_t>(a, size, options);
        } else if (dtype == torch::kFloat) {
          return make_tensor<float>(a, size, options);
        } else if (dtype == torch::kDouble) {
          return make_tensor<double>(a, size, options);
        } else if (dtype == torch::kBool) {
          return make_tensor<bool>(a, size, options);
        } else if (dtype == torch::kComplexFloat) {
          return make_tensor<c10::complex<float>>(a, size, options);
        } else if (dtype == torch::kComplexDouble) {
          return make_tensor<c10::complex<double>>(a, size, options);
        } else {
          throw std::runtime_error("Unsupported type");
        }
      });
}
