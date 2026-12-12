#include "exec.h"

EXEC(e_small)
EXEC(e_wide)

int main() { return RUN(e_small) | RUN(e_wide); }
