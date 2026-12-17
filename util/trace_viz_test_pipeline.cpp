// Minimal traced pipeline for the HalideTraceViz regression test. It stores
// pure red so the test can check both that frames were drawn and the byte
// order they were drawn in. The trace goes to the file named by
// HL_TRACE_FILE.

#include "Halide.h"

using namespace Halide;

int main() {
    Var x("x"), y("y"), c("c");

    Func red("red");
    red(x, y, c) = cast<uint8_t>(select(c == 0, 255, 0));
    red.compute_root().trace_stores();

    red.realize({16, 16, 3});
    return 0;
}
