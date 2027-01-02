# SPDX-License-Identifier: GPL-3.0-or-later
# The recognition cache checks the entire installed runtime. Keep compiler
# diagnostics such as __FILE__ independent of the random extraction directory.
get_filename_component(work_dir "${CMAKE_BINARY_DIR}" DIRECTORY)
add_compile_options("-ffile-prefix-map=${work_dir}=./transcribe-cpp")
