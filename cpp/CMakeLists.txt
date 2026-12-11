# Teveration 1 C++ runtime. Builds on PrismML's llama.cpp fork (it has the ternary tensor type and Qwen3.5):
#
#   git clone https://github.com/PrismML-Eng/llama.cpp && git -C llama.cpp checkout 43f31f400c66dd44ce52a044119db77c271fed06
#   cmake -S cpp -B build -DLLAMA_DIR=<that checkout> -DCMAKE_BUILD_TYPE=Release [-DGGML_CUDA=ON | -DGGML_VULKAN=ON | -DGGML_HIP=ON]
#   cmake --build build --config Release -j
cmake_minimum_required(VERSION 3.20)
project(teveration LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA_DIR "" CACHE PATH "checkout of PrismML-Eng/llama.cpp (branch prism)")
if(NOT EXISTS "${LLAMA_DIR}/include/llama.h")
    message(FATAL_ERROR "set -DLLAMA_DIR=<checkout of PrismML-Eng/llama.cpp>")
endif()

# The engine needs small changes to llama.cpp (cpp/patches). They are applied to the checkout here, once.
find_package(Git QUIET)
file(GLOB TEVERATION_PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/patches/*.patch")
list(SORT TEVERATION_PATCHES)
if(TEVERATION_PATCHES AND NOT GIT_FOUND)
    message(FATAL_ERROR "git is needed to apply cpp/patches to ${LLAMA_DIR}")
endif()
# The patches go in order, so the last one that is in the checkout says that every one before it is in as well (a
# later patch may change the lines of an earlier one, which then no longer reverses cleanly on its own).
set(patches_applied 0)
set(patch_index 0)
foreach(patch ${TEVERATION_PATCHES})
    math(EXPR patch_index "${patch_index} + 1")
    execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check --ignore-whitespace "${patch}"
                    WORKING_DIRECTORY "${LLAMA_DIR}" RESULT_VARIABLE already OUTPUT_QUIET ERROR_QUIET)
    if(already EQUAL 0)
        set(patches_applied ${patch_index})
    endif()
endforeach()
set(patch_index 0)
foreach(patch ${TEVERATION_PATCHES})
    get_filename_component(patch_name "${patch}" NAME)
    math(EXPR patch_index "${patch_index} + 1")
    if(patch_index LESS_EQUAL patches_applied)
        message(STATUS "llama.cpp patch already applied: ${patch_name}")
    else()
        execute_process(COMMAND "${GIT_EXECUTABLE}" apply --ignore-whitespace "${patch}"
                        WORKING_DIRECTORY "${LLAMA_DIR}" RESULT_VARIABLE failed ERROR_VARIABLE why)
        if(NOT failed EQUAL 0)
            message(FATAL_ERROR "cannot apply ${patch_name} to ${LLAMA_DIR} (is it the commit named in the README?): ${why}")
        endif()
        message(STATUS "llama.cpp patch applied: ${patch_name}")
    endif()
endforeach()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)          # one self-contained executable
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama.cpp EXCLUDE_FROM_ALL)
add_subdirectory(${LLAMA_DIR}/tools/mtmd mtmd EXCLUDE_FROM_ALL)      # the vision tower (clip.cpp)

add_library(teveration_core STATIC image_net.cpp backbone.cpp runtime.cpp clip_bpe.cpp bridge.cpp)
target_include_directories(teveration_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${LLAMA_DIR}/tools/mtmd ${LLAMA_DIR}/vendor)
target_include_directories(teveration_core PRIVATE ${LLAMA_DIR}/src)
target_link_libraries(teveration_core PUBLIC llama ggml mtmd)

add_executable(teveration main.cpp server.cpp)
target_link_libraries(teveration PRIVATE teveration_core cpp-httplib)
if(WIN32)
    target_link_libraries(teveration PRIVATE ws2_32)
endif()

# the C interface every binding uses: libteveration.dll / .so / .dylib
add_library(teveration_shared SHARED capi.cpp)
set_target_properties(teveration_shared PROPERTIES OUTPUT_NAME teveration PREFIX lib C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
target_link_libraries(teveration_shared PRIVATE teveration_core)

install(TARGETS teveration teveration_shared RUNTIME DESTINATION bin LIBRARY DESTINATION bin)
