#include "engine_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace svz {

std::vector<std::string> input_names(const Ort::Session& sess) {
    std::vector<std::string> names;
    size_t n = sess.GetInputCount();
    names.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto alloc = sess.GetInputNameAllocated(i, Ort::AllocatorWithDefaultOptions());
        names.emplace_back(alloc.get());
    }
    return names;
}

std::vector<std::string> output_names(const Ort::Session& sess) {
    std::vector<std::string> names;
    size_t n = sess.GetOutputCount();
    names.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto alloc = sess.GetOutputNameAllocated(i, Ort::AllocatorWithDefaultOptions());
        names.emplace_back(alloc.get());
    }
    return names;
}

std::vector<OrtValueOut> run_session(Ort::Session& sess,
                                     const std::vector<NamedTensor>& inputs) {
    std::map<std::string, const NamedTensor*> by_name;
    for (const auto& t : inputs) by_name[t.name] = &t;

    std::vector<Ort::Value> in_vals;
    std::vector<std::vector<int64_t>> i64_storage;  // keep alive
    std::vector<const char*> in_names;
    auto ins = input_names(sess);
    for (size_t idx = 0; idx < ins.size(); ++idx) {
        const std::string& n = ins[idx];
        auto it = by_name.find(n);
        if (it == by_name.end()) {
            throw std::runtime_error("missing input tensor: " + n);
        }
        const NamedTensor* t = it->second;
        auto type_info = sess.GetInputTypeInfo(idx);
        auto etype     = type_info.GetTensorTypeAndShapeInfo().GetElementType();
        if (t->is_int64 || etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            in_names.push_back(t->name.c_str());
            if (t->is_int64) {
                i64_storage.push_back(t->data_i64);
            } else {
                std::vector<int64_t> conv(t->data.begin(), t->data.end());
                i64_storage.push_back(std::move(conv));
            }
            auto& store = i64_storage.back();
            in_vals.push_back(Ort::Value::CreateTensor<int64_t>(
                Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault),
                store.data(), store.size(), t->shape.data(), t->shape.size()));
        } else {
            in_names.push_back(t->name.c_str());
            in_vals.push_back(Ort::Value::CreateTensor<float>(
                Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault),
                const_cast<float*>(t->data.data()), t->data.size(), t->shape.data(),
                t->shape.size()));
        }
    }

    std::vector<const char*> out_names_c;
    auto outs = output_names(sess);
    for (const auto& n : outs) out_names_c.push_back(n.c_str());

    auto outs_vals = sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(),
                              in_names.size(), out_names_c.data(), out_names_c.size());

    std::vector<OrtValueOut> result;
    result.reserve(outs_vals.size());
    for (auto& v : outs_vals) {
        OrtValueOut o;
        auto ti = v.GetTensorTypeAndShapeInfo();
        o.shape = ti.GetShape();
        size_t count = 1;
        for (auto d : o.shape) count *= (size_t)std::max<int64_t>(d, 0);
        if (ti.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            o.is_int64 = true;
            const int64_t* p = v.GetTensorData<int64_t>();
            o.data_i64.assign(p, p + count);
        } else {
            const float* p = v.GetTensorData<float>();
            o.data.assign(p, p + count);
        }
        result.push_back(std::move(o));
    }
    return result;
}

}  // namespace svz
