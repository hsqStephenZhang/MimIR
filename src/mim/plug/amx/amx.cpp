#include "mim/plug/amx/amx.h"

#include <mim/plugin.h>

using namespace mim;

/// The amx plugin only declares its axioms; the `ll` backend emits them.
MIM_PLUGIN_ENTRY(amx) {}
