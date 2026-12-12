#include "exec.h"

EXEC(e_layer)
EXEC(e_layer_big)
EXEC(e_softmax)
EXEC(e_softmax_big)
EXEC(e_single)
EXEC(e_single_big)

int main() {
    return RUN(e_single) | RUN(e_single_big) | RUN(e_layer) | RUN(e_layer_big) | RUN(e_softmax) | RUN(e_softmax_big);
}
