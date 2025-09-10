
add_executable(Assignment-2 main.cc kernel_launcher.cu)

if(GTest_FOUND)
  include(GoogleTest)
  add_executable(Assignment-2-tests tests.cc kernel_launcher.cu)
  target_link_libraries(
    Assignment-2-tests
    GTest::gtest_main
  )
  gtest_discover_tests(Assignment-2-tests)
endif()
