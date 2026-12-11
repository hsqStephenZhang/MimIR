add_library(salg STATIC)
target_sources(salg
    PRIVATE
        event.cpp
        foot.cpp
        law.cpp
        layout.cpp
)
target_include_directories(salg
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_compile_features(salg PUBLIC cxx_std_23)
