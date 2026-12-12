// What the launcher starts larp.exe with: the same as the package's bin\launch.ps1 (series-x.cmd,
// series-s.cmd), read from the same options.ini. Plain functions over texts; the unit tests and the parity
// test (tests/launcher) hold them against the script's own lines.
//
//   options.ini   the keys launch.ps1 knows, each with its check; a key it does not know is an error there
//                 and here. The AMD package's script knows more keys than the NVIDIA one's.
//   the plan      larp.exe's arguments, the LARP_ variables (every LARP_ variable of the launcher's own
//                 environment is dropped first, as the script drops the shell's), the working folder, the
//                 folders made before the start and the log.
//   input         launch.ps1 has one way to start (the program picks pad or keyboard by itself). Gamepad
//                 and keyboard + mouse add the variables the regular build's own launchers set for them
//                 (docs/launchers of the release); `auto` is launch.ps1 exactly.
//
// The title's program name and its skip-the-intro argument are written nowhere in this tree: they are read
// from the package's bin\launch.ps1 (title_facts).
#pragma once

#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ini.h"
#include "util.h"

namespace larp::launcher {

enum class Flavor : unsigned char { Nvidia, Amd, NativeAmd };
enum class Console : unsigned char { SeriesX, SeriesS };
enum class Input : unsigned char { Auto, Gamepad, KeyboardMouse };

[[nodiscard]] std::string_view name(Console v) noexcept;  // series-x, series-s
[[nodiscard]] std::string_view name(Input v) noexcept;    // auto, gamepad, kbm
[[nodiscard]] std::optional<Console> console_of(std::string_view text) noexcept;
[[nodiscard]] std::optional<Input> input_of(std::string_view text) noexcept;

// The package's flavor: BUILD.txt names the AMD build (`Windows AMD`); without the file, an options.ini
// with the AMD script's own key.
[[nodiscard]] Flavor flavor_of(std::string_view build_txt, const Ini& options);

// One key of options.ini as launch.ps1 has it.
struct OptionKey {
  std::string_view key;
  std::string_view shipped;  // the value when the file leaves the key out
  // The values to choose from, in the order to show them; empty for a key that takes a number or a version.
  std::vector<std::string_view> values;
  std::string_view rule;  // the sentence of the script's error: "frame_rate is 30, 40 or 60"
};
[[nodiscard]] std::vector<OptionKey> option_keys(Flavor flavor);
// Whether launch.ps1 takes `value` (already trimmed, lower case) for `key`.
[[nodiscard]] bool option_valid(Flavor flavor, std::string_view key, std::string_view value);

// options.ini as the script reads it: every key it knows, lower case, with the shipped value where the
// file names none.
using Options = std::map<std::string, std::string, std::less<>>;
// The script's errors are this function's: a value it refuses. A line that is no option of this package (a key
// it does not know, a line without `=`) is left out, as the script leaves it out with a warning; the warning's
// text goes to `warnings`.
[[nodiscard]] Result<Options> read_options(const Ini& ini, Flavor flavor, std::vector<std::string>* warnings = nullptr);

// Whether bin\ is another package's: bin\package.txt (the packer's stamp, as neo-t4) names another build than
// BUILD.txt's `Build:` line. The script's message then; nothing when either file names none (an older package).
[[nodiscard]] std::optional<std::string> package_mismatch(std::string_view build_txt, std::string_view package_txt);

// What the launcher takes from the package's own script.
struct TitleFacts {
  std::wstring program;     // the title's program, in the game's folder
  std::wstring skip_intro;  // the title argument the launchers give unless -Intro; may be empty
};
[[nodiscard]] Result<TitleFacts> title_facts(std::string_view launch_ps1);

struct LaunchRequest {
  Path root;  // the package's folder (LarpNeo), with bin\ in it
  Path title;  // the title's program, full path
  Console console = Console::SeriesX;
  Input input = Input::Auto;
  bool intro = false;  // keep the title's intro video
  Flavor flavor = Flavor::Nvidia;
  Options options;
  std::wstring skip_intro;
};

struct LaunchPlan {
  Path exe;  // bin\larp.exe
  Path cwd;  // the package's folder
  std::vector<std::wstring> args;
  std::map<std::wstring, std::wstring> env;  // the LARP_ variables, and no other
  std::vector<Path> folders;                 // made before the start: cache, data, logs
  Path log;                                  // logs\play.log (stdout; stderr is appended when the run ends)
};
[[nodiscard]] LaunchPlan plan_launch(const LaunchRequest& request);

// One argument as CommandLineToArgvW and the C runtime read it back: quoted when it is empty or has a
// blank, a tab or a quote in it, with backslashes before a quote doubled.
[[nodiscard]] std::wstring quote_arg(std::wstring_view arg);
[[nodiscard]] std::wstring command_line(const Path& exe, std::span<const std::wstring> args);

// The environment of the started program: `parent` (NAME=value strings) without any variable whose name
// starts with LARP_ (in any case), with the plan's variables, sorted as Windows wants them, each ended by
// a NUL and the block by one more.
[[nodiscard]] std::vector<wchar_t> environment_block(std::span<const std::wstring> parent,
                                                     const std::map<std::wstring, std::wstring>& set);
// The same as a list, for the tests.
[[nodiscard]] std::vector<std::wstring> environment_list(std::span<const std::wstring> parent,
                                                         const std::map<std::wstring, std::wstring>& set);

// Whether larp.exe's own help (`larp.exe --help`) lists a command: a line of it whose first word is the
// command. The launcher offers a tool only when the package's larp.exe has it.
[[nodiscard]] bool help_lists(std::string_view help, std::string_view command) noexcept;

// The first line of game-dir.txt: the game's folder.
[[nodiscard]] std::optional<Path> game_dir_of(std::string_view game_dir_txt);

// `Build: neo-t3 (...)` of BUILD.txt gives neo-t3; empty when the file does not say.
[[nodiscard]] std::string build_name_of(std::string_view build_txt);
// neo-t3 and neo-t3-amd give 3; none for another name.
[[nodiscard]] std::optional<u32> test_number_of(std::string_view tag) noexcept;

}  // namespace larp::launcher
