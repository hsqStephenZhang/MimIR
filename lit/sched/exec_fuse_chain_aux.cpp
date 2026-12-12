#include "exec.h"

EXEC(e_small)
EXEC(e_default)

int main() { return RUN(e_small) | RUN(e_default); }
