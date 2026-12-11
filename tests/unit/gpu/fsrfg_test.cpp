// fsrfg.rs: the creation flags, and a context made (its chain of descriptions, provider and memory), three frames
// generated (configuration, preparation and generation naming one frame number; DittoSR's first preparation) and
// destroyed with its last copy, on stand-in runtime entry points; the calls table and ffx's api put back.
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/fsrfg.h"

using namespace larp;
namespace fg = larp::gpu::fsrfg;
namespace fx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_calls;
fx::Context const kHandle = reinterpret_cast<fx::Context>(0x5150);

u32 __cdecl t_create(fx::Context* context, fx::Header* header, const void* alloc) {
  std::string chain;
  for (fx::Header* p = header; p != nullptr; p = p->next) chain += std::to_string(p->kind) + ",";
  const auto* d = reinterpret_cast<const fg::detail::CreateDesc*>(header);
  g_calls.push_back("create " + chain + " " + std::to_string(d->flags) + " " + std::to_string(d->display[0]) + " " +
                    std::to_string(d->format) + (alloc == nullptr ? "" : " alloc"));
  *context = kHandle;
  return fx::kOk;
}
u32 __cdecl t_destroy(fx::Context* context, const void*) {
  g_calls.push_back(*context == kHandle ? "destroy" : "destroy?");
  return 5;
}
u32 __cdecl t_configure(fx::Context*, const fx::Header* header) {
  const auto* d = reinterpret_cast<const fg::detail::Configure*>(header);
  g_calls.push_back("configure " + std::to_string(d->frame) + " " + std::to_string(d->flags) + " " +
                    std::to_string(d->rect[2]));
  return fx::kOk;
}
u32 __cdecl t_query(fx::Context*, fx::Header* header) {
  if (header->kind == fx::kQueryGetProviderVersion) {
    reinterpret_cast<fx::ProviderVersion*>(header)->name = "FSR 4.0.2";
    return fx::kOk;
  }
  reinterpret_cast<fg::detail::MemoryQuery*>(header)->usage->total = 3u << 20;
  return fx::kOk;
}
u32 __cdecl t_dispatch(fx::Context*, const fx::Header* header) {
  if (header->kind == fx::kDispatchFramegeneration) {
    const auto* d = reinterpret_cast<const fg::detail::Generate*>(header);
    g_calls.push_back("generate " + std::to_string(d->frame) + " " + std::to_string(d->transfer) + " " +
                      std::to_string(d->outputs[0].state));
    return d->frame == 2 ? 7u : fx::kOk;
  }
  const auto* d = reinterpret_cast<const fg::detail::Prepare*>(header);
  g_calls.push_back("prepare " + std::to_string(header->kind) + " " + std::to_string(d->frame) + " " +
                    std::to_string(d->vectors_scale[0]));
  return fx::kOk;
}
const fx::Api kApi{t_create, t_destroy, t_configure, t_query, t_dispatch};

const fx::Api* t_api(fx::Library) { return &kApi; }
std::optional<fx::BackendDx12> t_backend() {
  return fx::BackendDx12{fx::Header{fx::kCreateBackendDx12, nullptr}, reinterpret_cast<void*>(0xD0)};
}
fx::Resource t_resource(ID3D12Resource* texture, u32 state) {
  fx::Resource r;
  r.resource = texture;
  r.state = state;
  return r;
}
std::vector<std::string> g_lines;
void t_log(int level, const std::string& text) { g_lines.push_back(std::to_string(level) + " " + text); }

}  // namespace

TEST(fsrfg_flags_of_inputs_and_picture) {
  CK(fg::flags(false, false, false, 28) == 0);
  CK(fg::flags(true, false, false, 28) == fg::kDepthInverted);
  CK(fg::flags(false, true, true, 28) == (fg::kMotionVectorsJittered | fg::kMotionVectorsAtOutput));
  CK(fg::flags(false, false, false, 10) == fg::kHighDynamicRange);
  CK(fg::flags(true, true, true, 10) == 0x2e);
}

TEST(fsrfg_context_made_generates_numbered_frames_and_is_destroyed_with_its_last_copy) {
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  fg::FsrfgCalls c;
  c.api = t_api;
  c.backend = t_backend;
  c.resource = t_resource;
  c.provider = [](fx::Library, fx::Context* context) -> std::optional<std::string> {
    return *context == kHandle ? std::optional<std::string>("FSR 4.0.2") : std::nullopt;
  };
  c.log = t_log;
  c.fg_version = []() -> std::optional<std::string> { return std::nullopt; };
  fg::set_fsrfg_calls(c);
  g_calls.clear();
  g_lines.clear();
  {
    std::expected<fg::Context, std::string> made = fg::Context::make(fx::Library::Amd, {1920, 1080}, 10, {960, 540}, 8);
    CK(made.has_value());
    CK(made->provider == "FSR 4.0.2");
    CK(made->memory == (3u << 20));
    CK(made->library() == fx::Library::Amd);
    CK(g_calls.size() == 1);
    CK(g_calls[0] == "create 131073,131086,2, 8 1920 4");
    fg::Frame f;
    f.size = {1920, 1080};
    f.format = 10;
    f.vectors_scale = {0.0f, 2.0f};
    f.output = reinterpret_cast<ID3D12Resource*>(0x40);
    CK(made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f).has_value());
    CK(made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f).has_value());
    const std::expected<void, std::string> third = made->generate(reinterpret_cast<ID3D12GraphicsCommandList*>(0x80), f);
    CK(!third.has_value() && third.error() == "the generation returned FidelityFX 7");
    CK(made->next_frame() == 3);
    CK(g_calls[1] == "configure 0 8 1920");
    CK(g_calls[2] == "prepare 131084 0 1.000000");
    CK(g_calls[3] == "generate 0 2 2");
    CK(g_calls[9] == "generate 2 2 2");
    fg::Context copy = *made;
    made = std::unexpected(std::string("gone"));
    CK(g_calls.size() == 10);
  }
  CK(g_calls.size() == 11 && g_calls[10] == "destroy");
  CK(g_lines.size() == 1 && g_lines[0] == "2 frame generation: the context could not be destroyed result=5 generator=FSR");
  g_calls.clear();
  {
    std::expected<fg::Context, std::string> ditto = fg::Context::make(fx::Library::Ditto, {64, 64}, 28, {64, 64}, 0);
    CK(ditto.has_value());
    fg::Frame f;
    CK(ditto->generate(nullptr, f).has_value());
    CK(g_calls[2] == "prepare " + std::to_string(fx::kDispatchFramegenerationPrepare) + " 0 1.000000");
    CK(g_calls[3] == "generate 0 0 2");
  }
  c.api = [](fx::Library) -> const fx::Api* { return nullptr; };
  fg::set_fsrfg_calls(c);
  CK(fg::Context::make(fx::Library::Amd, {1, 1}, 28, {1, 1}, 0).error() == "no FidelityFX runtime");
  c.api = t_api;
  c.backend = []() -> std::optional<fx::BackendDx12> { return std::nullopt; };
  fg::set_fsrfg_calls(c);
  CK(fg::Context::make(fx::Library::Amd, {1, 1}, 28, {1, 1}, 0).error() == "no host device");
  fg::set_fsrfg_calls(before);
}

// Upstream #5617: LARP_FSR_FG_VERSION picks the newest offered AMD provider that is it or starts with it and a dot.
TEST(fsrfg_version_override_picks_the_newest_matching_amd_provider) {
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  fg::FsrfgCalls c;
  c.log = t_log;
  fg::set_fsrfg_calls(c);
  g_lines.clear();
  const fg::detail::Offered offered{{1, "2.3.4"}, {2, "3.1.4"}, {3, "3.1.6"}, {4, "4.0.1"}, {5, "4.1.2"}};
  using P = fg::detail::Provider;
  const auto pick = [&](fx::Library l, std::optional<std::string> req, const fg::detail::Offered& o) {
    return fg::detail::resolve_version_override(l, req, o);
  };
  CK(pick(fx::Library::Amd, "3.1", offered) == std::optional<P>(P{3, "3.1.6"}));
  CK(pick(fx::Library::Amd, "4", offered) == std::optional<P>(P{5, "4.1.2"}));
  CK(pick(fx::Library::Amd, " 4.0.1 ", offered) == std::optional<P>(P{4, "4.0.1"}));
  // "3.1" is not "3.10.0"; nothing offered is 9.9.
  CK(!pick(fx::Library::Amd, "3.1", {{9, "3.10.0"}}).has_value());
  CK(!pick(fx::Library::Amd, "9.9", offered).has_value());
  // DittoSR ignores it; blank asks for nothing.
  CK(!pick(fx::Library::Ditto, "3.1", offered).has_value());
  CK(!pick(fx::Library::Amd, "  ", offered).has_value());
  CK(g_lines.size() == 5);
  CK(g_lines[0].starts_with("1 frame generation: LARP_FSR_FG_VERSION selected a provider requested=3.1 selected=3.1.6"));
  CK(g_lines[4] == "2 frame generation: LARP_FSR_FG_VERSION matched no offered provider, using the runtime's default "
                   "requested=9.9 offered=2.3.4, 3.1.4, 3.1.6, 4.0.1, 4.1.2");
  CK(fg::detail::version_tuple("10.2b.x") == (std::vector<u32>{10, 2, 0}));
  CK(fg::detail::version_matches("FSR", "fsr.1") && !fg::detail::version_matches("", "3"));
  fg::set_fsrfg_calls(before);
}

TEST(fsrfg_create_falls_back_from_the_default_to_older_providers_in_order) {
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  fg::FsrfgCalls c;
  c.log = t_log;
  fg::set_fsrfg_calls(c);
  const fg::detail::Offered offered{{10, "2.3.4"}, {30, "4.0.1"}, {20, "3.1.6"}};
  std::vector<std::optional<u64>> tried;
  int asked = 0;
  const auto offered_of = [&]() -> const fg::detail::Offered& {
    ++asked;
    return offered;
  };
  const auto made = fg::detail::create_with_fallback(
      fx::Library::Amd, std::nullopt, offered_of, [&](std::optional<u64> ov) -> std::expected<std::string, std::string> {
        tried.push_back(ov);
        if (!ov) return std::unexpected(std::string("FidelityFX 6"));
        if (*ov == 20) return std::string("ctx-3.1.6");
        return std::unexpected(std::string("unexpected"));
      });
  CK(made == std::expected<std::string, std::string>(std::string("ctx-3.1.6")));
  CK(tried == (std::vector<std::optional<u64>>{std::nullopt, 20}));
  CK(asked == 1);
  // A pinned provider that fails is retried unpinned, once; DittoSR is tried as it is.
  tried.clear();
  const auto pinned = fg::detail::create_with_fallback(
      fx::Library::Amd, std::optional<fg::detail::Provider>(fg::detail::Provider{30, "4.0.1"}), offered_of,
      [&](std::optional<u64> ov) -> std::expected<std::string, std::string> {
        tried.push_back(ov);
        if (!ov) return std::string("ctx-default");
        return std::unexpected(std::string("FidelityFX 6"));
      });
  CK(pinned == std::expected<std::string, std::string>(std::string("ctx-default")));
  CK(tried == (std::vector<std::optional<u64>>{30, std::nullopt}));
  tried.clear();
  const auto ditto = fg::detail::create_with_fallback(
      fx::Library::Ditto, std::nullopt, offered_of, [&](std::optional<u64> ov) -> std::expected<std::string, std::string> {
        tried.push_back(ov);
        return std::unexpected(std::string("no"));
      });
  CK(!ditto.has_value() && tried == (std::vector<std::optional<u64>>{std::nullopt}) && asked == 1);
  fg::set_fsrfg_calls(before);
}

namespace {
std::vector<std::optional<u64>> g_overrides;
// Makes a context only with provider 20 chained after the backend.
u32 __cdecl t_create_old_only(fx::Context* context, fx::Header* header, const void*) {
  std::optional<u64> ov;
  for (fx::Header* p = header; p != nullptr; p = p->next) {
    if (p->kind == fx::kOverrideVersion) ov = reinterpret_cast<fx::OverrideVersion*>(p)->version;
  }
  g_overrides.push_back(ov);
  if (ov != std::optional<u64>(20)) return 6;
  *context = kHandle;
  return fx::kOk;
}
const fx::Api kOldOnlyApi{t_create_old_only, t_destroy, t_configure, t_query, t_dispatch};
}  // namespace

TEST(fsrfg_context_made_by_an_older_provider_when_the_newest_fails) {
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  fg::FsrfgCalls c;
  c.api = [](fx::Library) -> const fx::Api* { return &kOldOnlyApi; };
  c.backend = t_backend;
  c.resource = t_resource;
  c.provider = [](fx::Library, fx::Context*) -> std::optional<std::string> { return std::string("3.1.6"); };
  c.versions = [](fx::Library, u64 kind) -> fg::detail::Offered {
    return kind == fx::kCreateFramegeneration ? fg::detail::Offered{{20, "3.1.6"}, {30, "4.0.1"}}
                                              : fg::detail::Offered{};
  };
  c.fg_version = []() -> std::optional<std::string> { return std::nullopt; };
  c.log = t_log;
  fg::set_fsrfg_calls(c);
  g_overrides.clear();
  {
    const std::expected<fg::Context, std::string> made = fg::Context::make(fx::Library::Amd, {64, 64}, 28, {64, 64}, 0);
    CK(made.has_value() && made->provider == "3.1.6");
    CK(g_overrides == (std::vector<std::optional<u64>>{std::nullopt, 20}));
  }
  // Pinned to 4.0.1, which fails, then unpinned, which fails too: no context, no further tries.
  c.fg_version = []() -> std::optional<std::string> { return std::string("4.0"); };
  fg::set_fsrfg_calls(c);
  g_overrides.clear();
  const std::expected<fg::Context, std::string> failed = fg::Context::make(fx::Library::Amd, {64, 64}, 28, {64, 64}, 0);
  CK(!failed.has_value() && failed.error() == "the context could not be made (FidelityFX 6)");
  CK(g_overrides == (std::vector<std::optional<u64>>{30, std::nullopt}));
  fg::set_fsrfg_calls(before);
}
