#include "mim/plug/nvptx/phase/nvptx.h"

#include <cstdio>
#include <fstream>
#include <regex>
#include <sstream>

#include <fe/sys.h>

#include <mim/driver.h>
#include <mim/plugin.h>

#include <mim/plug/gpu/gpu.h>

#include "mim/plug/nvptx/nvptx.h"

using namespace std::string_literals;
using namespace std::string_view_literals;

namespace mim::plug::nvptx {

namespace {

struct NvptxCompileArgs {
    std::string host_ll_name, dev_ll_name, dev_ptx_name, dev_cubin_name, dev_fatbin_name, dev_bc_raw_name,
        dev_bc_opt_name;
#ifdef __linux__
    bool embed_device_code = true;
#else
    bool embed_device_code = false;
#endif
    bool embed_ptx   = true;
    bool embed_cubin = true;
    std::string compute_cap, libdevice_path;
    std::string link_llvm_args, opt_args, llc_args, ptxas_args, fatbinary_args;
};

constexpr auto Default_Compute_Cap = "75";
/// What `opt` runs on a module that links libdevice, whose functions it has to inline.
constexpr auto Opt_Libdevice = R"(-passes="default<O2>,nvvm-reflect")";
/// What `opt` runs on kernels of one cell per work-item.
/// Unrolling a cell's reduction first lets `default<O2>` narrow its index arithmetic, which stays 64 bits wide
/// otherwise.
constexpr auto Opt_Cells
    = R"(-passes="function(sroa,instcombine<no-verify-fixpoint>,loop-mssa(licm),loop-unroll),default<O2>,nvvm-reflect")";
/// What `opt` runs on any other module.
/// Measured on H200: `default<O2>` slows the contraction kernels of a convolution by a sixth, these passes speed every
/// kernel up.
/// `llc` merges neighbouring loads into one of a vector only where their alignment is known.
constexpr auto Opt_Kernels
    = R"(-passes="function(sroa,instcombine<no-verify-fixpoint>,loop-mssa(licm),loop-unroll,jump-threading,correlated-propagation,dse,adce,simplifycfg,instcombine<no-verify-fixpoint>,infer-alignment),nvvm-reflect")";

std::string get_compute_capability() {
    auto nvidia_smi = fe::sys::require_cmd("nvidia-smi");
    auto out        = fe::sys::exec(std::format("{} --query-gpu=compute_cap --format=csv,noheader", nvidia_smi));
    std::erase_if(out, ::isspace);
    // out should now have form "7.5" referencing the compute capability "sm_75"

    auto dot_pos = out.find('.');
    if (dot_pos == std::string::npos) {
        std::println(std::cerr, "Could not determine compute capability, continuing with default: '{}'.",
                     Default_Compute_Cap);
        return Default_Compute_Cap;
    }

    for (size_t i = 0; i < out.size(); ++i) {
        if (i == dot_pos) continue;
        if (!std::isdigit(out[i])) {
            std::println(std::cerr, "Could not determine compute capability, continuing with default: '{}'.",
                         Default_Compute_Cap);
            return Default_Compute_Cap;
        }
    }

    auto compute_cap = std::format("{}{}", out.substr(0, dot_pos), out.substr(dot_pos + 1));
    std::println(std::cout, "Determined compute capability to be '{}'", compute_cap);
    return compute_cap;
}

constexpr auto Libdevice_Name = "libdevice.10.bc"sv;

std::optional<std::filesystem::path> parse_nvcc_profile(const std::filesystem::path& cuda_bin_path) {
    auto profile_path = cuda_bin_path / "nvcc.profile";
    if (!std::filesystem::exists(profile_path)) return std::nullopt;

    std::ifstream file(profile_path);
    if (!file.is_open()) return std::nullopt;

    std::string line, top_dir, lib_dir;

    while (std::getline(file, line)) {
        std::erase_if(line, ::isspace);
        if (line.starts_with("TOP=")) {
            auto macro_pos = line.find("$(_HERE_)/");
            if (macro_pos == std::string::npos) break;
            top_dir = line.substr(macro_pos + 10);
        }
        if (line.starts_with("NVVMIR_LIBRARY_DIR=")) {
            auto macro_pos = line.find("$(TOP)/");
            if (macro_pos == std::string::npos) break;
            lib_dir = line.substr(macro_pos + 7);
        }
    }
    if (top_dir.empty() || lib_dir.empty()) return std::nullopt;
    auto path          = cuda_bin_path / top_dir / lib_dir / Libdevice_Name;
    auto resolved_path = path.lexically_normal();
    if (!std::filesystem::exists(resolved_path)) return std::nullopt;
    return resolved_path;
}

std::string find_libdevice() {
    auto nvcc = fe::sys::find_cmd("nvcc");
    if (std::filesystem::exists(nvcc)) {
        auto nvcc_path     = std::filesystem::canonical(nvcc);
        auto cuda_bin_path = nvcc_path.parent_path();
        if (auto libdevice_path = parse_nvcc_profile(cuda_bin_path)) return libdevice_path->string();
    }
    if (const char* cuda_home_env = std::getenv("CUDA_HOME")) {
        auto libdevice_path = std::filesystem::path(cuda_home_env) / "nvvm" / "libdevice" / Libdevice_Name;
        if (std::filesystem::exists(libdevice_path)) return libdevice_path.string();
    }
    auto debian_fallback = std::filesystem::path("/usr/lib/nvidia-cuda-toolkit/libdevice/") / Libdevice_Name;
    if (std::filesystem::exists(debian_fallback)) return debian_fallback.string();

    fe::throwf<fe::sys::CmdNotFound>(
        MIM_NVPTX_BE "unable to find `{}`; try setting the `CUDA_HOME` environment variable", Libdevice_Name);
}

void link_libdevice(const NvptxCompileArgs& c) {
    if (!std::filesystem::exists(c.libdevice_path))
        fe::throwf(MIM_NVPTX_BE "libdevice path does not exist: `{}`", c.libdevice_path);
    auto llvm_link = fe::sys::require_cmd("llvm-link");
    fe::sys::require_run(std::format("{} {} {} {} -o {}", llvm_link, c.link_llvm_args, c.dev_ll_name, c.libdevice_path,
                                     c.dev_bc_raw_name));
}

/// The kernels that compute one output cell per work-item, which `Opt_Libdevice` compiles faster than `Opt_Kernels`,
/// and those among them that run a tree, which `Opt_Cells` compiles faster still.
constexpr auto Cell_Kernels = "^mapReduceKernel_";
constexpr auto Cell_Trees   = "^(mapReduceCellTreeKernel|padTreeKernel|concatTreeKernel)_";
constexpr auto All_Cells    = "^(mapReduceKernel|mapReduceCellTreeKernel|padTreeKernel|concatTreeKernel)_";

struct KernelKinds {
    bool cells = false, trees = false, others = false, helpers = false;
};

/// Which kinds of functions the device module @p ll defines.
KernelKinds kernel_kinds(const std::string& ll) {
    std::ifstream in(ll);
    std::string line;
    KernelKinds k;
    while (std::getline(in, line)) {
        if (!line.starts_with("define ")) continue;
        auto at = line.find('@');
        if (!line.starts_with("define ptx_kernel ") || at == std::string::npos)
            k.helpers = true;
        else if (auto name = std::string_view(line).substr(at + 1); name.starts_with("mapReduceKernel_"))
            k.cells = true;
        else if (name.starts_with("mapReduceCellTreeKernel_") || name.starts_with("padTreeKernel_")
                 || name.starts_with("concatTreeKernel_"))
            k.trees = true;
        else
            k.others = true;
    }
    return k;
}

void optimize_bytecode(const NvptxCompileArgs& c, bool uses_libdevice) {
    auto opt_input = uses_libdevice ? c.dev_bc_raw_name : c.dev_ll_name;
    auto opt       = fe::sys::require_cmd("opt");
    auto run_opt   = [&](std::string_view args, const std::string& in, const std::string& out) {
        fe::sys::require_run(std::format("{} -mtriple=nvptx64-nvidia-cuda {} {} -o {}", opt, args, in, out));
    };
    if (!c.opt_args.empty()) return run_opt(c.opt_args, opt_input, c.dev_bc_opt_name);
    if (uses_libdevice) return run_opt(Opt_Libdevice, opt_input, c.dev_bc_opt_name);

    // Measured on H200: `Opt_Kernels` makes a kernel of one cell per work-item a third slower than `Opt_Libdevice`.
    auto k = kernel_kinds(opt_input);
    if ((!k.cells && !k.trees) || k.helpers) return run_opt(Opt_Kernels, opt_input, c.dev_bc_opt_name);
    if (!k.others && !k.trees) return run_opt(Opt_Libdevice, opt_input, c.dev_bc_opt_name);
    if (!k.others && !k.cells) return run_opt(Opt_Cells, opt_input, c.dev_bc_opt_name);

    auto extract = fe::sys::require_cmd("llvm-extract");
    auto link    = fe::sys::require_cmd("llvm-link");
    std::string parts;
    auto part = [&](bool any, const char* funcs, bool del, const char* passes, const char* suffix) {
        if (!any) return;
        auto bc = c.dev_bc_opt_name + suffix;
        fe::sys::require_run(
            std::format("{}{} --rfunc='{}' {} -o {}", extract, del ? " --delete" : "", funcs, opt_input, bc));
        run_opt(passes, bc, bc);
        parts += " " + bc;
    };
    part(k.cells, Cell_Kernels, false, Opt_Libdevice, ".cells.bc");
    part(k.trees, Cell_Trees, false, Opt_Cells, ".trees.bc");
    part(k.others, All_Cells, true, Opt_Kernels, ".rest.bc");
    fe::sys::require_run(std::format("{}{} -o {}", link, parts, c.dev_bc_opt_name));
}

void compile2ptx(const NvptxCompileArgs& c, bool use_opt_bc) {
    auto compile_input = use_opt_bc ? c.dev_bc_opt_name : c.dev_ll_name;
    auto llc           = fe::sys::require_cmd("llc");
    fe::sys::require_run(std::format("{} -march=nvptx64 -mcpu=sm_{} {} {} -o {}", llc, c.compute_cap, c.llc_args,
                                     compile_input, c.dev_ptx_name));
}

u64 sm_max_smem_bytes(std::string_view sm) {
    if (sm == "75") return 65536;
    if (sm == "80" || sm == "87") return 166912;
    if (sm == "86" || sm == "89") return 101376;
    if (sm == "90" || sm == "90a") return 232448;
    int num = 0;
    for (char ch : sm) {
        if (ch >= '0' && ch <= '9')
            num = num * 10 + (ch - '0');
        else
            break;
    }
    if (num >= 90) return 232448;
    if (num >= 86) return 101376;
    if (num >= 80) return 166912;
    if (num >= 75) return 65536;
    return 49152;
}

void compile2cubin(const NvptxCompileArgs& c, const DeviceEmitFlags& flags) {
    auto ptxas = fe::sys::require_cmd("ptxas");
    auto cmd   = std::format("{} -v -arch=sm_{} {} {} -o {} 2>&1", ptxas, c.compute_cap, c.ptxas_args, c.dev_ptx_name,
                             c.dev_cubin_name);
    std::println(std::cout, "{} -arch=sm_{} {} {} -o {}", ptxas, c.compute_cap, c.ptxas_args, c.dev_ptx_name,
                 c.dev_cubin_name);
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) fe::throwf(MIM_NVPTX_BE "failed to invoke ptxas: {}", cmd);
    std::string out;
    char buf[4096];
    while (size_t n = fread(buf, 1, sizeof(buf), pipe))
        out.append(buf, n);
    int rc = pclose(pipe);
    if (rc != 0) fe::throwf(MIM_NVPTX_BE "ptxas failed (exit {}):\n{}", rc, out);

    // Verify exact hardware SMEM and per-CTA register file limits before embedding cubin.
    constexpr u64 Max_Regs_Per_Cta = 65536;
    u64 max_smem                   = sm_max_smem_bytes(c.compute_cap);
    std::regex re_entry(R"(Compiling entry function '([^']+)')");
    std::regex re_regs(R"(Used (\d+) registers)");
    std::regex re_smem(R"((\d+) bytes smem)");
    std::string cur_entry;
    std::istringstream iss(out);
    for (std::string line; std::getline(iss, line);) {
        std::smatch m;
        if (std::regex_search(line, m, re_entry)) {
            cur_entry = m[1].str();
            if (auto dit = flags.dynamic_shared.find(cur_entry); dit != flags.dynamic_shared.end()) {
                if (dit->second > max_smem)
                    fe::throwf(MIM_NVPTX_BE
                               "kernel `{}` requires {} bytes of dynamic shared memory, exceeding sm_{} limit of {} bytes",
                               cur_entry, dit->second, c.compute_cap, max_smem);
            }
        } else if (!cur_entry.empty()) {
            if (std::regex_search(line, m, re_regs)) {
                u64 regs = std::stoull(m[1].str());
                if (auto tit = flags.kernel_threads.find(cur_entry); tit != flags.kernel_threads.end()) {
                    u64 nt = tit->second;
                    if (nt > 0 && regs * nt > Max_Regs_Per_Cta)
                        fe::throwf(MIM_NVPTX_BE
                                   "kernel `{}` uses {} registers/thread x {} threads = {} registers/CTA, exceeding {} limit",
                                   cur_entry, regs, nt, regs * nt, Max_Regs_Per_Cta);
                }
            }
            if (std::regex_search(line, m, re_smem)) {
                u64 static_smem = std::stoull(m[1].str());
                u64 dyn_smem    = 0;
                if (auto dit = flags.dynamic_shared.find(cur_entry); dit != flags.dynamic_shared.end())
                    dyn_smem = dit->second;
                u64 total_smem = static_smem + dyn_smem;
                if (total_smem > max_smem)
                    fe::throwf(MIM_NVPTX_BE
                               "kernel `{}` requires {} bytes of shared memory, exceeding sm_{} limit of {} bytes",
                               cur_entry, total_smem, c.compute_cap, max_smem);
            }
        }
    }
}

void compile2fatbin(const NvptxCompileArgs& c) {
    auto fatbinary = fe::sys::require_cmd("fatbinary");
    auto ptx_args  = ""s;
    if (c.embed_ptx) {
        ptx_args = std::format("--image3=kind=ptx,sm={},file={}", c.compute_cap, c.dev_ptx_name);
        if (!c.ptxas_args.empty()) ptx_args += std::format(" --cmdline={}", c.ptxas_args);
    }
    auto cubin_args = ""s;
    if (c.embed_cubin) cubin_args = std::format("--image3=kind=elf,sm={},file={}", c.compute_cap, c.dev_cubin_name);
    fe::sys::require_run(std::format("{} --create={} -64 {} {} {}", fatbinary, c.dev_fatbin_name, c.fatbinary_args,
                                     ptx_args, cubin_args));
}

} // namespace

class Emit : public Phase {
public:
    using Phase::Phase;

    void start() override {
        auto name = world().name() ? world().name().str() : "a"s;

        auto c            = NvptxCompileArgs{};
        c.host_ll_name    = name + ".ll"s;
        c.dev_ll_name     = name + "_dev.ll"s;
        c.dev_ptx_name    = name + "_dev.ptx"s;
        c.dev_cubin_name  = name + "_dev.cubin"s;
        c.dev_fatbin_name = name + "_dev.fatbin"s;
        c.dev_bc_raw_name = name + "_dev_raw.bc"s;
        c.dev_bc_opt_name = name + "_dev_opt.bc"s;

        world().log().d("nvptx backend args: {}", fe::Join(args()));

        // clang-format off
        if (auto v = arg_value(args(), "o", "output"))          c.host_ll_name   = *v;
        if (auto v = arg_value(args(), "o-dev", "output-dev"))  c.dev_ll_name    = *v;
        if (auto v = arg_value(args(), "sm"))                   c.compute_cap    = *v;
        if (auto v = arg_value(args(), "libdevice"))            c.libdevice_path = *v;
        if (auto v = arg_value(args(), "Xlink_llvm"))           c.link_llvm_args = *v;
        if (auto v = arg_value(args(), "Xopt"))                 c.opt_args       = *v;
        if (auto v = arg_value(args(), "Xllc"))                 c.llc_args       = *v;
        if (auto v = arg_value(args(), "Xptxas"))               c.ptxas_args     = *v;
        if (auto v = arg_value(args(), "Xfatbinary"))           c.fatbinary_args = *v;
        if (auto b = arg_bool(args(), {"embed"}, {"no-embed"})) c.embed_device_code = *b;
        if (arg_flag(args(), "no-ptx-embed"))                   c.embed_ptx         = false;
        if (arg_flag(args(), "no-cubin-embed"))                 c.embed_cubin       = false;
        // clang-format on

        auto rt = ll::arg_rt(args());

        auto split_apply_phase = Phase::create(world().driver().phases(), world().annex<gpu::split_apply>());
        auto setup_phase
            = split_apply_phase.get()->expect<RWPhase>("the phase for `gpu.split_apply` to be an `RWPhase`");
        setup_phase->run();

        DeviceEmitFlags device_flags;
        {
            auto dev_out = Out(c.dev_ll_name);
            device_flags = emit_device(setup_phase->new_world(), *dev_out.os());
        }
        if (c.embed_device_code) {
            if (!c.embed_ptx && !c.embed_cubin)
                fe::throwf(MIM_NVPTX_BE "embedding requested with no images (neither PTX nor CUBIN)");
            try {
                if (c.compute_cap.empty()) c.compute_cap = get_compute_capability();
                if (device_flags.uses_wgmma && c.compute_cap == "90") c.compute_cap = "90a";
                bool run_opt = device_flags.uses_libdevice || device_flags.uses_wgmma
                            || driver().arg_nat("nvptx", "opt").value_or(1) != 0;
                if (device_flags.uses_libdevice) {
                    if (c.libdevice_path.empty()) c.libdevice_path = find_libdevice();
                    link_libdevice(c);
                }
                if (run_opt) optimize_bytecode(c, device_flags.uses_libdevice);
                compile2ptx(c, run_opt);
                compile2cubin(c, device_flags);
                compile2fatbin(c);
            } catch (const fe::sys::CmdNotFound& e) {
                log().w("{}; not embedding device code", e.what());
                c.embed_device_code = false;
            }
        }
        auto device_fatbin_file = c.embed_device_code ? std::optional(c.dev_fatbin_name) : std::nullopt;
        auto host_out           = Out(c.host_ll_name);
        emit_host(setup_phase->old_world(), *host_out.os(), device_fatbin_file, device_flags.dynamic_shared, rt);

        if (c.embed_device_code) {
            std::println(std::cout, "Unified (Fat) LLVM IR written to {}", c.host_ll_name);
        } else {
            std::println(std::cout, "Host-only LLVM IR written to {}", c.host_ll_name);
            std::println(std::cout, "Device-only LLVM IR written to {}", c.dev_ll_name);
        }
    }
};

} // namespace mim::plug::nvptx

using namespace mim;

static void reg_phases(Flags2Phases& phases) { Phase::hook<plug::nvptx::emit, plug::nvptx::Emit>(phases); }

// clang-format off
static constexpr PluginArg known_args[] = {
    {"o=<file>, output=<file>",         "Writes the host LLVM IR to `<file>` instead of the default `<world>.ll`/`a.ll`; `<file>` may be `-` for stdout."},
    {"o-dev=<file>, output-dev=<file>", "Writes the device LLVM IR to `<file>` instead of the default `<world>_dev.ll`/`a_dev.ll`; `<file>` may be `-` for stdout."},
    {"rt=embed, rt=extern",             "Like `ll`'s `rt`, but for the host module's C runtime wrappers such as `@mim_cu_check`."},
    {"embed, no-embed",                 "Embeds the compiled device binary into the host LLVM IR, or doesn't; the default is `embed` on Linux and `no-embed` elsewhere."},
    {"no-ptx-embed",                    "When embedding: omits the PTX image from the fat binary (default: both PTX and CUBIN)."},
    {"no-cubin-embed",                  "When embedding: omits the CUBIN image from the fat binary (default: both PTX and CUBIN)."},
    {"opt=<n>",                         "When embedding: runs `opt` with `Xopt` over the device module (`1` by default); with `0` only a module that links libdevice goes through it."},
    {"pool=<n>",                        "With `1`, a freed device block is kept for the next allocation of its size instead of going back to the driver; the process holds its peak device memory."},
    {"sm=<SM>",                         "When embedding: compiles the device binary for compute capability `sm_<SM>`."},
    {"libdevice=<path>",                "When embedding and linking libdevice: uses the NVVM library at `<path>` instead of locating it via the CUDA paths."},
    {"Xlink_llvm=<args>",               "When embedding and linking libdevice: passes `<args>` to `link_llvm` (default: none)."},
    {"Xopt=<args>",                     "When embedding: passes `<args>` to `opt` (default: `-passes=\"default<O2>,nvvm-reflect\"` for a module that links libdevice, a shorter pipeline for any other)."},
    {"Xllc=<args>",                     "When embedding: passes `<args>` to `llc` (default: none)."},
    {"Xptxas=<args>",                   "When embedding: passes `<args>` to `ptxas` (default: none); also passed to `fatbinary` via `--cmdline` when the PTX image is embedded."},
    {"Xfatbinary=<args>",               "When embedding: passes `<args>` to `fatbinary` (default: none)."},
};

static constexpr PluginEnv known_envs[] = {
    {"CUDA_HOME", "Root of the CUDA installation to locate `libdevice` in, if the CUDA paths do not yield one."},
};
// clang-format on

MIM_PLUGIN_ENTRY(nvptx) {
    plugin.register_phases = reg_phases;
    plugin.args            = known_args;
    plugin.num_args        = std::size(known_args);
    plugin.envs            = known_envs;
    plugin.num_envs        = std::size(known_envs);
}
