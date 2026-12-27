// Compile the production driver against the deterministic ring only in T4 fault fixtures.
#ifndef NINFER_FILE_READ_QUEUE_TEST_BACKEND
#error "test ring backend required"
#endif
#include "core/file_read_queue.cpp"
