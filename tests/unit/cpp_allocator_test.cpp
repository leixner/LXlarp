#include "check.h"

#include <cstdint>
#include <mimalloc.h>
#include <new>

TEST(cpp_allocator_uses_mimalloc) {
  auto* p = new char[64];
  CHECK(mi_is_in_heap_region(p));
  delete[] p;

  auto* aligned = static_cast<char*>(operator new(128, std::align_val_t{64}));
  CHECK((reinterpret_cast<std::uintptr_t>(aligned) & 63u) == 0u);
  CHECK(mi_is_in_heap_region(aligned));
  operator delete(aligned, std::align_val_t{64});
}
