add_mim_plugin(sched
    SOURCES
        bridge.cpp
        decode.cpp
        elab.cpp
        encode.cpp
        math_spec.cpp
        normalizers.cpp
        run.cpp
        sched.cpp
    PRIVATE
        salg
        mim_sched_lower
        mim_sched_machine
)

# Enforce layered dependency direction (11 §5, 23 §3):
# `mim_sched_lower` (L) does not link `mim_sched_machine` (verification VM).
add_library(mim_sched_lower STATIC lower.cpp)
add_dependencies(mim_sched_lower mim_internal_sched)
target_include_directories(mim_sched_lower
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(mim_sched_lower PRIVATE libmim salg)
set_target_properties(mim_sched_lower PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mim_sched_machine STATIC machine.cpp)
add_dependencies(mim_sched_machine mim_internal_sched)
target_include_directories(mim_sched_machine
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(mim_sched_machine PRIVATE libmim salg)
set_target_properties(mim_sched_machine PROPERTIES POSITION_INDEPENDENT_CODE ON)

# `bridge.cpp` reads `tensor` operations and `normalize_mark` builds `ll` annotations without `sched.mim` loading those plugins.
add_dependencies(mim_sched mim_internal_tensor mim_internal_ll)
