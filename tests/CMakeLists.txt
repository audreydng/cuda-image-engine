add_executable(run_tests
    test_image.cpp
    test_filters.cpp
    test_kernels.cpp
)

target_include_directories(run_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/cuda
)

target_link_libraries(run_tests
    image_engine
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(run_tests)
