ninfer_add_test(ninfer_hy4_flash_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

# T6: matched-history logits and the BF16E4 head's exactness (real model, real GPU).
ninfer_add_test(ninfer_hy4_flash_t6_matched_logits_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_t6_matched_logits.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_t6_matched_logits_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_t6_bf16e4_head_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_t6_bf16e4_head.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_t6_bf16e4_head_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_hy4_flash_prompt_staging_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_staging_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_staging_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_cached_experts_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cached_experts_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_cached_experts_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Milestone 5 track T1 (T1.1): the prompt-span budget and elastic mini-bank decisions of
# src/core/prompt_span_budget.h. Host only: no CUDA, no artifact, no device.
ninfer_add_test(ninfer_hy4_flash_prompt_span_budget_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_budget.cpp")

# Milestone 5 track T1 (T1.1): prompt spans on a real artifact, ported from
# iamwavecut/ninfer-all PR #1425 (429f9dac3) and extended with the span-size boundaries. Needs a
# device, the artifact and the M4 service stopped; skips (77) without NINFER_HY4_FLASH_ARTIFACT.
ninfer_add_test(ninfer_hy4_flash_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_t3_graph_phases_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_t3_graph_phases_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_t3_graph_phases_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_ready_first_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ready_first.cu"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_ready_first_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_ready_first_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ready_first_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_ready_first_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Hy4.1 M5 T5 (integration-only registration; see evidence-m5-t5/bind/t5_tests_cmake.patch).
ninfer_add_test(ninfer_hy4_t5_controller_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_t5_controller.cpp")

ninfer_add_test(ninfer_hy4_t5_router_parity_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_t5_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_t5_router_parity_test PROPERTIES SKIP_RETURN_CODE 77)
