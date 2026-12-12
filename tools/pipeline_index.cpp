// Export only the pipeline features used for offline warmup ranking.
#include <filesystem>
#include <iostream>
#include <unordered_map>

#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"

int main(int argc, char** argv) {
  namespace pipe = larp::gpu::pipeline;
  if (argc != 2) return 1;
  const auto input = pipe::detail::read_file(std::filesystem::path(argv[1]) / "created-pipelines.bin");
  if (!input || input->empty()) return 2;
  pipe::created::GraphicsStates states;
  std::unordered_map<const pipe::GraphicsState*, std::size_t> ids;
  const auto whole = pipe::created::visit_listed(*input, [&](const pipe::created::Listed& record) {
    const auto [state, description] = record.graphics_cached(states);
    if (!state || record.shaders.empty()) return;
    const auto id = ids.try_emplace(state.get(), ids.size()).first->second;
    std::cout << record.key_with(description) << ' ' << state->takes_quad_mask() << ' ' << std::dec << id;
    for (const auto& [stage, hash] : record.shaders) std::cout << ' ' << stage << '=' << std::hex << hash;
    std::cout << '\n';
  });
  return whole == input->size() && std::cout.flush() ? 0 : 3;
}
