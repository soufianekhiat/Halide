#include "Halide.h"
#include <stdio.h>

using namespace Halide;

// The last update shares the pure var y with the update before it, but doesn't
// read f, so it can't stand in for that update's dependence on earlier stages.
int check(bool specialize, bool flag) {
    const int size = 16;
    Var x{"x"}, y{"y"};
    Func f{"f"}, g{"g"};
    Param<bool> p;

    f(x, y) = x + 100 * y;
    f(x, y) += 1;
    if (specialize) {
        f(0, y) = select(p, f(0, y), 23);
        f.update(1).specialize(p);
        f.update(1).specialize(!p);
    } else {
        f(0, y) = 23;
    }
    g(x, y) = f(x - 1, y - 1) + f(x + 1, y + 1);
    f.compute_root();
    p.set(flag);

    auto expected = [&](int x, int y) {
        return x == 0 && !(specialize && flag) ? 23 : x + 100 * y + 1;
    };
    Buffer<int> out = g.realize({size, size});
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            int correct = expected(x - 1, y - 1) + expected(x + 1, y + 1);
            if (out(x, y) != correct) {
                printf("out(%d, %d) = %d instead of %d\n", x, y, out(x, y), correct);
                return 1;
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (check(false, false) || check(true, false) || check(true, true)) {
        return 1;
    }
    printf("Success!\n");
    return 0;
}
