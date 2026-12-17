# Drives the HalideTraceViz regression test: records a trace from a tiny
# pipeline, renders it to raw RGBA frames, and checks that the frames are the
# expected size and carry the colour the pipeline stored.
#
# PIPELINE, VIZ, WORK_DIR, WIDTH and HEIGHT are supplied with -D.

set(trace "${WORK_DIR}/trace_viz_test.hltrace")
set(frames "${WORK_DIR}/trace_viz_test.rgba")
file(REMOVE "${trace}" "${frames}")

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "HL_TRACE_FILE=${trace}" "${PIPELINE}"
    RESULT_VARIABLE status)
if (NOT status EQUAL 0)
    message(FATAL_ERROR "Tracing pipeline failed: ${status}")
endif ()

if (NOT EXISTS "${trace}")
    message(FATAL_ERROR "Pipeline wrote no trace to ${trace}")
endif ()

execute_process(
    COMMAND "${VIZ}" --size ${WIDTH} ${HEIGHT} --timestep 64 --hold 2
            --decay 256 256 --rgb 2 --zoom 1 --min 0 --max 255
            --move 0 0 --func red --input "${trace}"
    OUTPUT_FILE "${frames}"
    RESULT_VARIABLE status)
if (NOT status EQUAL 0)
    message(FATAL_ERROR "HalideTraceViz failed: ${status}")
endif ()

math(EXPR frame_bytes "${WIDTH} * ${HEIGHT} * 4")
file(SIZE "${frames}" frames_size)
if (frames_size EQUAL 0)
    message(FATAL_ERROR "HalideTraceViz produced no frames")
endif ()

math(EXPR remainder "${frames_size} % ${frame_bytes}")
if (NOT remainder EQUAL 0)
    message(FATAL_ERROR
            "Frame data is ${frames_size} bytes, not a multiple of ${frame_bytes}")
endif ()

# The pipeline stores pure red over the whole frame, so the first pixel of the
# final frame pins both that something was drawn and the byte order it was
# drawn in. Red landing anywhere but the low byte means the frame buffer and
# the video encoder disagree about the pixel format.
math(EXPR last_frame "${frames_size} - ${frame_bytes}")
file(READ "${frames}" pixel OFFSET ${last_frame} LIMIT 4 HEX)
if (NOT pixel MATCHES "^ff0000")
    message(FATAL_ERROR
            "Final frame starts with pixel ${pixel}, expected pure red (ff0000..)")
endif ()
