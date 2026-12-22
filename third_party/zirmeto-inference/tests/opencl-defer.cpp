#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

// No OpenCL installation or GPU required.
using cl_kernel = int *;
#include "../tools/android-opencl/deferred.h"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

static void consume(cl_kernel actual, cl_kernel expected) {
    CHECK(actual == expected);
}

int main() {
    using namespace zi_opencl;
    Kernel absent, unused;
    consume(absent, nullptr);
    unused.bind(std::make_shared<Program>([] { std::abort(); }));

    for (int pass = 0; pass < 2; ++pass) {
        Kernel first, second;
        int handles[] = {101, 202};
        std::atomic<int> builds{0};
        std::weak_ptr<int> capture;
        {
            auto source = std::make_shared<int>(17);
            capture = source;
            auto common = std::make_shared<Program>([&, source] {
                CHECK(*source == 17);
                ++builds;
                first.value = &handles[0];
                second.value = &handles[1];
            });
            first.bind(common);
            second.bind(common);
        }
        CHECK(!capture.expired() && builds == 0);
        std::vector<std::thread> readers;
        std::atomic<bool> start{false};
        for (int i = 0; i < 8; ++i) {
            readers.emplace_back([&, i] {
                while (!start.load()) std::this_thread::yield();
                if (i % 2) consume(second, &handles[1]);
                else consume(first, &handles[0]);
            });
        }
        start = true;
        for (auto & reader : readers) reader.join();
        consume(first, &handles[0]);
        consume(second, &handles[1]);
        CHECK(builds == 1 && capture.expired());
    }
}
