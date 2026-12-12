#include "exec.h"

EXEC(e_fused)
EXEC(e_apart)

int main() { return RUN(e_fused) | RUN(e_apart); }
