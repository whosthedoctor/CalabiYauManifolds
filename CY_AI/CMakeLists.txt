cmake_minimum_required(VERSION 3.20)
project(CY_AI CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ──────────────────────────────────────────────────────────────────────────────
# LibTorch
#   pip install torch, then:
#     python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
#   Paste the result into CLion CMake options as -DCMAKE_PREFIX_PATH=...
# ──────────────────────────────────────────────────────────────────────────────
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# ──────────────────────────────────────────────────────────────────────────────
# Dependencies via FetchContent
# ──────────────────────────────────────────────────────────────────────────────
include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG        v0.15.3
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(httplib)

# ──────────────────────────────────────────────────────────────────────────────
# Source files
# ──────────────────────────────────────────────────────────────────────────────
set(SOURCES
    src/main.cpp
    src/config/Config.cpp
    src/manifold/CYManifold.cpp
    src/rl/RewardFunction.cpp
    src/training/TrainingLoop.cpp
    src/training/CheckpointManager.cpp
    src/ipc/MetricsServer.cpp
)

add_executable(CY_AI ${SOURCES})

target_include_directories(CY_AI PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(CY_AI PRIVATE
    "${TORCH_LIBRARIES}"
    nlohmann_json::nlohmann_json
    httplib::httplib
    pthread
)

target_compile_options(CY_AI PRIVATE
    -Wno-deprecated-declarations
    -Wno-unused-parameter
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/config/config.json
    ${CMAKE_CURRENT_BINARY_DIR}/config/config.json
    COPYONLY
)
