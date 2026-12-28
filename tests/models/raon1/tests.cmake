ninfer_add_test(ninfer_raon1_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_raon1.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_raon1_wp4.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/test_raon1_wp9.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)
set_tests_properties(ninfer_raon1_test PROPERTIES SKIP_RETURN_CODE 77)

# Layer-ahead expert prefetch for prompt spans (models/raon1/span_prefetch.h): host planning tests plus a GPU
# protocol stress with the same stream / event structure as run_prompt_span (real span::Prefetcher).
ninfer_add_test(ninfer_raon1_span_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_span_prefetch.cu"
  TEST_ARGS stress 12)
set_tests_properties(ninfer_raon1_span_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_raon1_image_layout_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_raon1_image_layout.cpp")
