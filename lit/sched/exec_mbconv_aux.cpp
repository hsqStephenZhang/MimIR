#include "exec.h"

EXEC(e_lines)
EXEC(e_bands)
EXEC(e_redo)

int main() { return RUN(e_lines) | RUN(e_bands) | RUN(e_redo); }
