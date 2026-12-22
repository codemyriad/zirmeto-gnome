#!/usr/bin/env bash
# Build the isolated Android Vulkan benchmark from a verified upstream tarball.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
archive=${1:?transcribe.cpp archive}
out=${2:?new build directory}
ndk=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}
echo "2549f11a50447b95db742844b0c1f7c9eb4a9fa9408aa23ff800e34aa7a1a8a2  $archive" | sha256sum -c -
mkdir "$out"
out=$(realpath "$out")
mkdir "$out"/{src,include,probe}
tar xf "$archive" -C "$out/src" --strip-components=1
for p in transcribe-cpu-pool cpu-encoder-cancel cpu arm64; do
    patch --batch --fuzz=0 -p1 -d "$out/src" <"$root/patches/$p.patch"
done
patch --batch --fuzz=0 -p1 -d "$out/src" <"$root/tools/android-vulkan/adreno.patch"
ln -s /usr/include/{spirv,vulkan,vk_video} "$out/include/"
cp -r "$root"/{CMakeLists.txt,cmake,cpu,inference.c,inference.h,tools} "$out/probe/"
patch --batch --fuzz=0 -p1 -d "$out/probe" <"$root/tools/android-vulkan/benchmark.patch"
cmake -S "$out/probe" -B "$out/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DZI_BUILD_BENCHMARK=ON \
    -DZI_TRANSCRIBE_SOURCE="$out/src" -DVulkan_INCLUDE_DIR="$out/include" \
    -DVulkan_GLSLC_EXECUTABLE="$(command -v glslc)" \
    -DSPIRV-Headers_DIR=/usr/share/cmake/SPIRV-Headers -DGGML_VULKAN_SPIRV_INCLUDE_DIR="$out/include"
cmake --build "$out/build" --parallel 6 --target zi-benchmark
"$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" "$out/build/zi-benchmark" -o "$out/zi-benchmark"
