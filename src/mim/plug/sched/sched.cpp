#include "mim/plug/sched/sched.h"

#include <mim/plugin.h>

using namespace mim;

static constexpr PluginArg known_args[] = {
    {"strict=<n>", "Fail the compilation where `sched.replay` or `sched.peak` rejects a schedule (`1`) instead of "
                   "reporting an error and leaving the call stuck (default `0`)."},
    {"math=<spec>", "Default math specification for `sched.lower`, `sched.naive`, and `sched.replay`: "
                    "`torch` (default), `strict`, or `fast`."},
};

MIM_PLUGIN_ENTRY(sched) {
    plugin.register_normalizers = plug::sched::register_normalizers;
    plugin.args                 = known_args;
    plugin.num_args             = std::size(known_args);
}
