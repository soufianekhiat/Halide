#include "Halide.h"

using namespace Halide;

int main(int argc, char **argv) {
    Var x, y, xi, yi;

    ImageParam input(Float(32), 2);

    Func filtered;
    filtered(x, y) = input(x, y);
    filtered.compute_root();

    Func false_func;
    false_func() = cast<bool>(0);

    Func result;
    result(x, y) = select(false_func(), filtered(x, y), input(0, 0));

    // The bounds required on the input depend on filtered, but
    // filtered is not going to be computed because it simplified away
    // entirely. This test ensures things compile anyway.
    result.compile_jit();

    {
        // all_r has an update definition, so it can't be inlined, but its
        // only use is an argument that conv2D_xy ignores, so it is never
        // realized. Bounds inference must still handle the loops that
        // produce no stage. Keep the Func names: they decide the order of
        // the stages, and other names don't reach the bad case.
        Var x("x"), c("c");
        Func f0("f0"), all_r("all_r"), conv("conv2D_xy"), sliced("sliced"), casted("casted");
        f0(x) = x;
        RDom r(0, 3);
        all_r(x) = 0;
        all_r(x) += f0(x) * r;
        conv(x, c) = f0(x - 1) + f0(x + 1);
        sliced(x) = conv(x, all_r(x));
        casted(x) = sliced(x);
        f0.compute_root();
        Buffer<int> out = casted.realize({16});
        for (int i = 0; i < out.width(); i++) {
            if (out(i) != 2 * i) {
                printf("out(%d) = %d instead of %d\n", i, out(i), 2 * i);
                return 1;
            }
        }
    }

    printf("Success!\n");
    return 0;
}
