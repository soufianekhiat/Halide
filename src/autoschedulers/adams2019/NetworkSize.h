#ifndef HALIDE_NETWORK_SIZE_H
#define HALIDE_NETWORK_SIZE_H

namespace Halide {
// The size of the best cost model network found. Needed by the cost
// model and also the cost model training script.
const int head1_channels = 8, head1_w = 40, head1_h = 7;
// Schedule features per stage, as stored in featurization files.
const int num_schedule_features = 39;
// Features of the machine the schedule runs on, appended to the schedule
// features of every stage: vector width in bytes, threads, physical cores,
// L2 cache per core in KB, L3 cache in KB, clock in MHz. Zero means unknown.
const int num_machine_features = 6;
const int head2_channels = 24, head2_w = num_schedule_features + num_machine_features;
const int conv1_channels = 32;
}  // namespace Halide

#endif  // HALIDE_NETWORK_SIZE_H
