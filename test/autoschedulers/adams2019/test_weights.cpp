#include "Weights.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace Halide;
using namespace Halide::Internal;

namespace {

void check(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "Failure: %s\n", what);
        exit(1);
    }
}

// The machine feature columns of head2_filter are zero, and the schedule
// feature columns match the reference.
bool machine_columns_zero_and_rest_equal(const Weights &w, const Weights &ref) {
    bool ok = true;
    for (int c = 0; c < head2_channels; c++) {
        for (int x = 0; x < head2_w; x++) {
            if (x < num_schedule_features) {
                ok = ok && w.head2_filter(c, x) == ref.head2_filter(c, x);
            } else {
                ok = ok && w.head2_filter(c, x) == 0.0f;
            }
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s path/to/baseline.weights\n", argv[0]);
        return 1;
    }

    // The checked-in weights have no machine features.
    Weights old_format;
    check(old_format.load_from_file(argv[1]), "loading weights without machine features");
    bool any_nonzero = false;
    for (int c = 0; c < head2_channels; c++) {
        for (int x = 0; x < num_schedule_features; x++) {
            any_nonzero = any_nonzero || old_format.head2_filter(c, x) != 0.0f;
        }
    }
    check(any_nonzero, "schedule feature weights were read");
    check(machine_columns_zero_and_rest_equal(old_format, old_format), "machine feature weights are zero");

    // Weights with machine features survive a save and load unchanged.
    Weights randomized;
    randomized.randomize(1);
    std::stringstream stream;
    check(randomized.save(stream), "saving");
    Weights reloaded;
    check(reloaded.load(stream), "loading what was saved");
    std::stringstream again;
    check(reloaded.save(again), "saving again");
    check(again.str() == stream.str(), "save and load round trip");

    // The directory format: a head2 file without the machine columns.
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "adams2019_test_weights";
    std::filesystem::create_directories(dir);
    check(old_format.save_to_dir(dir.string()), "saving to a directory");
    {
        const std::string head2 = (dir / "head2_conv1_weight.data").string();
        std::ofstream f(head2, std::ios::binary | std::ios::trunc);
        f.write((const char *)old_format.head2_filter.data(),
                head2_channels * num_schedule_features * sizeof(float));
    }
    Weights from_dir;
    from_dir.randomize(2);
    check(from_dir.load_from_dir(dir.string()), "loading a directory without machine features");
    check(machine_columns_zero_and_rest_equal(from_dir, old_format), "directory machine feature weights are zero");
    std::filesystem::remove_all(dir);

    printf("Success!\n");
    return 0;
}
