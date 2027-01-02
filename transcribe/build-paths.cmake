# SPDX-License-Identifier: GPL-3.0-or-later
# The recognition cache checks the entire installed runtime. Keep compiler
# diagnostics such as __FILE__ independent of the random extraction directory.
get_filename_component(work_dir "${CMAKE_BINARY_DIR}" DIRECTORY)
add_compile_options("-ffile-prefix-map=${work_dir}=./transcribe-cpp")

# Fedora's compiler notes include the unmodified C++ source argument on
# the CPU feature objects. Keep the notes, flags and any existing launcher.
if("$ENV{CXXFLAGS}" MATCHES "redhat-annobin-cc1")
    if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
        set(CMAKE_CXX_COMPILER_LAUNCHER "$ENV{CMAKE_CXX_COMPILER_LAUNCHER}")
    endif()
    list(PREPEND CMAKE_CXX_COMPILER_LAUNCHER
        bash "${CMAKE_CURRENT_LIST_DIR}/relative-source.sh" "${work_dir}/src")
endif()
