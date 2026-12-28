target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense_requant.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/engram.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/bf16e4_head.cu"
  "${CMAKE_CURRENT_LIST_DIR}/cpu_experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dfly21.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/prefill_opt.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ready_first_controller.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ready_first_t4_binding.cpp"
)
target_compile_definitions(ninfer_model_runtime PUBLIC NINFER_HY41_T2_READY_FIRST=1)
target_compile_definitions(ninfer_model_runtime PUBLIC NINFER_HY41_T2_T4_BINDING=1)
target_link_libraries(ninfer_model_runtime PRIVATE ${NINFER_CUBLAS_TARGET})
