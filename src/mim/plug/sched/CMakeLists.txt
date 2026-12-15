add_mim_plugin(sched
    SOURCES
        bridge.cpp
        cost.cpp
        decode.cpp
        elab.cpp
        encode.cpp
        fusion.cpp
        math_spec.cpp
        normalizers.cpp
        run.cpp
        sched.cpp
        target_map.cpp
    PRIVATE
        salg
        mim_sched_target
        mim_sched_lower
        mim_sched_machine
)

# Enforce layered dependency direction (11 §5, 23 §3):
#   - `mim_sched_target` (T) has zero dependency on Lower or Machine.
#   - `mim_sched_lower` (L) links T, never Machine.
#   - `mim_sched_machine` (verification VM) links T, never Lower.
add_library(mim_sched_target STATIC target.cpp layout_port.cpp)
add_dependencies(mim_sched_target mim_internal_sched)
target_include_directories(mim_sched_target
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(mim_sched_target PRIVATE libmim salg)
set_target_properties(mim_sched_target PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mim_sched_lower STATIC lower.cpp tile_port.cpp)
add_dependencies(mim_sched_lower mim_internal_sched)
target_include_directories(mim_sched_lower
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(mim_sched_lower PRIVATE libmim salg mim_sched_target)
set_target_properties(mim_sched_lower PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(mim_sched_machine STATIC machine.cpp)
add_dependencies(mim_sched_machine mim_internal_sched)
target_include_directories(mim_sched_machine
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(mim_sched_machine PRIVATE libmim salg mim_sched_target)
set_target_properties(mim_sched_machine PROPERTIES POSITION_INDEPENDENT_CODE ON)

# `bridge.cpp` reads `tensor` operations and `normalize_mark` builds `ll` annotations without `sched.mim` loading those plugins.
add_dependencies(mim_sched mim_internal_tensor mim_internal_ll)
