ninfer_add_test(ninfer_raon1_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_raon1.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)
set_tests_properties(ninfer_raon1_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_raon1_image_layout_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_raon1_image_layout.cpp")
