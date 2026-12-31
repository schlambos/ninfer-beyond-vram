ninfer_add_test(ninfer_xing4_1_flash_frontend_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_xing4_1_flash_parity_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_parity.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_xing4_1_flash_parity_test PROPERTIES SKIP_RETURN_CODE 77)
