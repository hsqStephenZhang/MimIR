#include "exec.h"

EXEC(e_div)
EXEC(e_tail)
EXEC(e_m1)
EXEC(e_n1)
EXEC(e_nt)
EXEC(e_bmm)
EXEC(e_bias)
EXEC(e_chain)
EXEC(e_packed)

int main() {
    return RUN(e_packed) | RUN(e_div) | RUN(e_tail) | RUN(e_m1) | RUN(e_n1) | RUN(e_nt) | RUN(e_bmm) | RUN(e_bias)
         | RUN(e_chain);
}
