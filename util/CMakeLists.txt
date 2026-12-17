# HalideTraceViz encodes video directly, so it is only built when FFmpeg is
# available.
find_package(FFmpeg)
if (FFmpeg_FOUND)
    add_executable(HalideTraceViz HalideTraceViz.cpp)
    target_link_libraries(HalideTraceViz PRIVATE
        Halide::Halide Halide::Tools
        FFmpeg::avcodec FFmpeg::avformat FFmpeg::avutil FFmpeg::swscale)

    if (WITH_TESTS)
        add_executable(trace_viz_test_pipeline trace_viz_test_pipeline.cpp)
        target_link_libraries(trace_viz_test_pipeline PRIVATE Halide::Halide)

        add_test(NAME util_trace_viz
                 COMMAND ${CMAKE_COMMAND}
                         -DPIPELINE=$<TARGET_FILE:trace_viz_test_pipeline>
                         -DVIZ=$<TARGET_FILE:HalideTraceViz>
                         -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}
                         -DWIDTH=16 -DHEIGHT=16
                         -P ${CMAKE_CURRENT_SOURCE_DIR}/trace_viz_test.cmake)
        set_tests_properties(util_trace_viz PROPERTIES LABELS util)
    endif ()
endif ()

add_executable(HalideTraceDump HalideTraceDump.cpp HalideTraceUtils.cpp)
target_link_libraries(HalideTraceDump PRIVATE Halide::Halide Halide::ImageIO Halide::Tools)
