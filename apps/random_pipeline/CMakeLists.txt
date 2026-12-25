cmake_minimum_required(VERSION 3.28)
project(random_pipeline)

enable_testing()

# Set up language settings
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS NO)

# Find Halide
find_package(Halide REQUIRED)

# Generator
add_halide_generator(random_pipeline.generator SOURCES random_pipeline_generator.cpp)

# Each seed is a different pipeline. Build and run a few small ones, scheduled
# greedily (beam size 1) to keep the build short.
foreach (seed IN ITEMS 1 2 3)
    set(name random_pipeline_${seed})
    add_halide_library(
        ${name}
        FROM random_pipeline.generator
        GENERATOR random_pipeline
        AUTOSCHEDULER Halide::Adams2019
        PARAMS seed=${seed} max_stages=6 autoscheduler.beam_size=1
        REGISTRATION ${name}_registration
    )

    add_executable(${name}_run ${${name}_registration})
    target_link_libraries(${name}_run PRIVATE ${name} Halide::RunGenMain)

    add_test(NAME ${name}_app COMMAND ${name}_run --estimate_all --benchmarks=all --success)
    set_tests_properties(
        ${name}_app
        PROPERTIES
        LABELS random_pipeline
        PASS_REGULAR_EXPRESSION "Success!"
        SKIP_REGULAR_EXPRESSION "\\[SKIP\\]"
    )
endforeach ()
