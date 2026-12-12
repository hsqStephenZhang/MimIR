add_mim_plugin(sched
    SOURCES
        bridge.cpp
        decode.cpp
        elab.cpp
        encode.cpp
        lower.cpp
        math_spec.cpp
        normalizers.cpp
        run.cpp
        sched.cpp
    PRIVATE
        salg
)

# `bridge.cpp` reads `tensor` operations and `normalize_mark` builds `ll` annotations without `sched.mim` loading those plugins.
add_dependencies(mim_sched mim_internal_tensor mim_internal_ll)
