#include "exec.h"

EXEC(e_row)
EXEC(e_band)

int main() { return RUN(e_row) | RUN(e_band); }
