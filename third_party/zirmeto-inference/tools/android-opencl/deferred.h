#ifndef ZI_OPENCL_DEFERRED_H
#define ZI_OPENCL_DEFERRED_H

#include <functional>
#include <memory>
#include <mutex>
#include <utility>

// A program can define many kernels. Capture the original build and all
// its clCreateKernel calls together, dropping their inputs after first use.
namespace zi_opencl {
class Program {
    std::once_flag once;
    std::function<void()> build;

public:
    explicit Program(std::function<void()> fn) : build(std::move(fn)) {}

    void ensure() {
        std::call_once(once, [this] {
            // The original loader builds one program at a time. Keep that
            // property even when two users first request different programs.
            static std::mutex compiler;
            std::lock_guard<std::mutex> lock(compiler);
            build();
            build = {};
        });
    }
};

// Slots live in the device context, never in global state. The build callback
// writes the original handles. Every consumer gets a ready cl_kernel even if
// it reads the slot outside the normal dispatch path.
class Kernel {
    std::shared_ptr<Program> program;

public:
    cl_kernel value = nullptr;
    Kernel() = default;
    Kernel(const Kernel &) = delete;
    Kernel & operator=(const Kernel &) = delete;

    void bind(const std::shared_ptr<Program> & pending) { program = pending; }

    operator cl_kernel() const {
        if (program) program->ensure();
        return value;
    }
};
}  // namespace zi_opencl
#endif
