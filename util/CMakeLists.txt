# HalideTraceViz encodes video directly, so it is only built when FFmpeg is
# available.
find_package(FFmpeg)
if (FFmpeg_FOUND)
    add_executable(HalideTraceViz HalideTraceViz.cpp)
    target_link_libraries(HalideTraceViz PRIVATE
        Halide::Halide Halide::Tools
        FFmpeg::avcodec FFmpeg::avformat FFmpeg::avutil FFmpeg::swscale)
endif ()

add_executable(HalideTraceDump HalideTraceDump.cpp HalideTraceUtils.cpp)
target_link_libraries(HalideTraceDump PRIVATE Halide::Halide Halide::ImageIO Halide::Tools)
