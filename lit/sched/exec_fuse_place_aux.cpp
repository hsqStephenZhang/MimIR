#include "exec.h"

EXEC(e_bias_exp)
EXEC(e_window)
EXEC(e_window4)

int main() { return RUN(e_bias_exp) | RUN(e_window) | RUN(e_window4); }
