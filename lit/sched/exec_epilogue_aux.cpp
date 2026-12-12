#include "exec.h"

EXEC(e_relu)
EXEC(e_affine)
EXEC(e_relu_bias)
EXEC(e_add_bias)
EXEC(e_fn)

int main() { return RUN(e_fn) | RUN(e_relu) | RUN(e_affine) | RUN(e_relu_bias) | RUN(e_add_bias); }
