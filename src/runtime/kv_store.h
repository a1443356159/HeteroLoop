#pragma once
#include "runtime/kv_manager.h"

namespace heteroloop {
// Compatibility for existing embeddings. There is one manager, not a second store.
using KvStore = KvManager;
} // namespace heteroloop
