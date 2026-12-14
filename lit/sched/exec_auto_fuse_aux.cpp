#include "exec.h"
EXEC(shared)
extern "C" void split_path(float*);
extern "C" uint64_t frontier_count();
extern "C" void first_plan(float*);
int main() {
    if (frontier_count() != 5) return 1;
    return RUN(shared) | exec_agree("split", split_path, shared_ref, shared_outs, shared_cells())
         | exec_agree("indexed", first_plan, shared_ref, shared_outs, shared_cells());
}
