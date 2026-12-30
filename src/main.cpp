#include "qldpc/b8_io.hpp"
#include "qldpc/benchmark.hpp"
#include "qldpc/css_code.hpp"
#include "qldpc/decoder.hpp"
#include "qldpc/dem_loader.hpp"
#include "qldpc/simd_kernels.hpp"
#include "qldpc/sliding_window.hpp"
#include "qldpc/stats.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace qldpc;

std::string make_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4u) & 0x0Fu]);
                    out.push_back(kHex[ch & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::uint64_t parse_u64_cli(const std::string& raw, const char* flag, int base = 10) {
    std::size_t pos = 0;
    while (pos < raw.size() && std::isspace(static_cast<unsigned char>(raw[pos]))) ++pos;
    if (pos >= raw.size() || raw[pos] == '-') {
        throw std::invalid_argument(std::string(flag) + " must be a non-negative integer, got '" + raw + "'");
    }
    std::size_t end = 0;
    const unsigned long long val = std::stoull(raw, &end, base);
    while (end < raw.size() && std::isspace(static_cast<unsigned char>(raw[end]))) ++end;
    if (end != raw.size()) {
        throw std::invalid_argument(std::string("Invalid integer for ") + flag + ": '" + raw + "'");
    }
    return static_cast<std::uint64_t>(val);
}

int parse_threads_cli(const std::string& raw) {
    std::size_t end = 0;
    const int val = std::stoi(raw, &end);
    while (end < raw.size() && std::isspace(static_cast<unsigned char>(raw[end]))) ++end;
    if (end != raw.size() || val < 0) {
        throw std::invalid_argument("--threads must be a non-negative integer (0 = auto), got '" + raw + "'");
    }
    return val;
}

std::string sanitize_tag(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

std::string save_json_file(const std::string& tag, const std::string& json_body) {
    std::filesystem::create_directories("results");
    const std::string path = "results/" + make_timestamp() + "_" + sanitize_tag(tag) + ".json";
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to write JSON report to " + path);
    }
    ofs << json_body;
    ofs.close();
    std::cout << "Saved JSON report -> " << path << "\n";
    return path;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]   (run with no flags for interactive menu)\n\n"
        << "Code selection:\n"
        << "  --code <name>          steane, surface3, surface5, bb72, bb144 (default: steane)\n"
        << "  --hx/--hz/--lx/--lz    Load arbitrary ASCII/CSV CSS code matrices\n"
        << "  --dem <path>           Load Stim Detector Error Model (.dem) for circuit-level noise\n"
        << "  --export-bb <dir>      Export built-in BB72 & BB144 Hx,Hz,Lx,Lz CSV files to <dir>\n"
        << "  --self-test            Run built-in Steane [[7,1,3]] + BB72/BB144 sanity check\n"
        << "  --memory-report        Print L1/L2/L3 cache-fit & hot buffer footprint report\n\n"
        << "4-Stage Pipeline Toggles:\n"
        << "  --stage0 / --no-stage0 Enable/disable Stage-0 local syndrome preprocessor (default: on)\n"
        << "  --s0-hint              Enable optional Stage-0 local LLR hint biasing (default: off)\n"
        << "  --s0-hint-strength <v> Hint strength (default: 0.35)\n"
        << "  --layered / --flooding BP update schedule: layered (default, ~2x faster p99) or flooding\n"
        << "  --schedule <mode>      layered | flooding\n"
        << "  --stage1-iter <N>      Max Stage-1 NMS-BP iterations (default: 18)\n"
        << "  --stage1-stall-limit N Early handoff to Stage 2 after N zero-flip iters (default: 5)\n"
        << "  --adaptive-alpha       Adaptive alpha(i) = 1 - 2^(-i) (default)\n"
        << "  --alpha <val>          Fixed normalization alpha\n"
        << "  --llr-clip <val>       LLR clipping bound (default: 25.0)\n"
        << "  --relay / --no-relay   Enable/disable Stage-2 Relay-BP (default: on)\n"
        << "  --pre-iter <N>         Pre-leg uniform-memory iterations (default: 6)\n"
        << "  --num-sets <N>         Explicit max Relay legs (disables adaptive budget cap)\n"
        << "  --adaptive-budget      Enable scale-aware Stage-2 leg cap (default: on)\n"
        << "  --no-adaptive-budget   Disable scale-aware Stage-2 leg cap\n"
        << "  --leg-stag-limit <N>   Abort Stage 2 after N stagnant legs (default: 2)\n"
        << "  --set-max-iter <N>     Max iterations per relay leg (default: 18)\n"
        << "  --gamma0 <val>         Pre-leg memory strength gamma0 (default: 0.25)\n"
        << "  --gamma-min <val>      Disordered gamma lower bound (<0 forgets, default: -0.30)\n"
        << "  --gamma-max <val>      Disordered gamma upper bound (default: 0.70)\n"
        << "  --stop-nconv <N>       Early-stop after N valid solutions (default: 1)\n"
        << "  --stall-limit <N>      Abort frozen relay leg after N zero-flip iters (default: 4)\n"
        << "  --stage3 / --no-stage3 Enable/disable Stage-3 clustered tail post-processor (default: on)\n"
        << "  --no-bitflip           Disable Stage-3a oscillation-guided bit flip\n"
        << "  --no-osd               Disable Stage-3b localized Cluster OSD-0\n"
        << "  --osd-cs <order>       Stage-3b/3c OSD Combination Sweep order (default: 0; e.g. 4, 7)\n"
        << "  --ensemble-size <M>    Perturbed-prior ensemble size (default: 1; challenge=4, nuclear=8)\n"
        << "  --ensemble-delta <d>   Relative prob perturbation for members m>=1 (default: 1e-4)\n"
        << "  --coset-voting         Enable degenerate coset Log-Sum-Exp voting (on in challenge/nuclear)\n"
        << "  --no-coset-voting      Disable coset LSE voting (use single-solution argmin W_true(e))\n"
        << "  --consensus-stop <N>   Early-exit ensemble after N unanimous BP members (0=off; ch=2, nuc=3)\n"
        << "  --race-slice <N>       Interleaved PanDEMonium legs per round-robin slice (0=seq; rt/ch=5, nuc=8)\n"
        << "  --conf-max-cluster <N> Stage-1 confidence gate max flipped cluster size (0=off; rt=2)\n"
        << "  --conf-min-margin <v>  Stage-1 confidence gate min |post_llr| on flips (0=off; rt=4.0)\n"
        << "  --astar-beam <N>       Stage-3c Residual Beam-A* beam width (0=off; rt/ch=16, nuc=32)\n"
        << "  --astar-max-exp <N>    Stage-3c Residual Beam-A* max expansions (default: 128)\n"
        << "  --feed                 Enable FEED-SIMD (Free Energy Estimator, arXiv:2612.35012)\n"
        << "  --feed-light-descent   Enable lightweight Stage-2 greedy valley descent (realtime)\n"
        << "  --feed-runs <R>        Legacy/optional FEED run budget override\n"
        << "  --feed-osd-topk <M>    Legacy/optional FEED OSD top-K override\n"
        << "  --feed-votes <v>       FEED class vote early-stop threshold (feed=3, ch=5, nuc=7)\n"
        << "  --bitflip-k <N>        Top-K oscillating variables in Stage 3a (default: 16)\n"
        << "  --accuracy-mode        No Stage-0/1 early exit; multi-solution min-weight/coset voting\n"
        << "  --preset <name>        fast | feed | realtime | challenge | nuclear\n\n"
        << "Benchmark & Ablation:\n"
        << "  --noise <model>        z (independent Z) or depol (code-capacity depolarizing)\n"
        << "  --shots <N>            Max shots (default: 20000)\n"
        << "  --max-errors <N>       Stop early after N logical/frame errors (0 = run all shots)\n"
        << "  --warmup <N>           Warmup shots (default: 300)\n"
        << "  --p <val>              Physical error rate p (default: 0.03)\n"
        << "  --seed <uint64>        Deterministic RNG seed (decimal or 0x hex)\n"
        << "  --ablate               Run 4-stage ablation on BB72 & BB144 (p=0.001..0.03)\n"
        << "  --batch-b8             High-throughput binary Stim .b8 batch decode/benchmark mode\n"
        << "  --threads <N>          Worker threads for --batch-b8 (default: 1; 0 = auto cores)\n"
        << "  --dets-b8 <path>       Input detector events file (.b8 little-endian bit-packed)\n"
        << "  --obs-b8 <path>        Optional input actual observables file (.b8) for LER\n"
        << "  --out-b8 <path>        Optional output predicted observables file (.b8)\n"
        << "  --gen-b8-prefix <pfx>  Save sampled DEM shots to <pfx>.dets.b8 & <pfx>.obs.b8\n"
        << "  --num-rounds <N>       Rounds per shot for per-round LER calculation (optional)\n"
        << "  --window-size <W>      Enable overlapping sliding-window decoding (width W dets)\n"
        << "  --commit-size <C>      Leading detectors committed per window slide (1 <= C <= W)\n"
        << "  --decode-stdin         Batch-decode syndromes from stdin\n"
        << "  --json                 Print JSON to stdout\n"
        << "  --save-json            Save structured JSON under results/\n"
        << "  --help                 Show help\n";
}

bool run_builtin_self_test(bool save_json = false) {
    const CSSCode steane = CSSCode::make_steane_7_1_3();
    std::string reason;
    if (!steane.verify_css_invariants(&reason)) {
        std::cerr << "[FAIL] Steane CSS invariants: " << reason << "\n";
        return false;
    }

    DecoderConfig cfg{};
    cfg.stage1.max_iter = 20;
    cfg.stage1.adaptive_alpha = true;
    cfg.stage1.llr_clip = 25.0;
    cfg.stage0.enabled = true;
    cfg.relay.enabled = true;
    cfg.stage3.enabled = true;

    RelayBPDecoder dec_z(steane.hx, cfg);
    RelayBPDecoder dec_x(steane.hz, cfg);

    const Scalar prior_llr = RelayBPDecoder::prob_to_llr(0.05);
    std::vector<Scalar> priors(steane.num_qubits, prior_llr);
    std::vector<Bit> err(steane.num_qubits, 0);
    std::vector<Bit> syn(steane.hx.num_checks(), 0);
    std::vector<Bit> corr(steane.num_qubits, 0);
    std::vector<Bit> res(steane.num_qubits, 0);

    for (int q = -1; q < static_cast<int>(steane.num_qubits); ++q) {
        std::fill(err.begin(), err.end(), 0);
        if (q >= 0) err[static_cast<std::size_t>(q)] = 1;

        steane.hx.compute_syndrome(err, syn);
        const DecodeResult rz = dec_z.decode(syn, priors, corr);
        if (!rz.converged || corr != err) {
            std::cerr << "[FAIL] Steane Z recovery failed for qubit " << q << "\n";
            return false;
        }
        for (std::size_t i = 0; i < steane.num_qubits; ++i) res[i] = static_cast<Bit>(err[i] ^ corr[i]);
        if (CSSCode::has_logical_error(res, steane.lx)) return false;

        steane.hz.compute_syndrome(err, syn);
        const DecodeResult rx = dec_x.decode(syn, priors, corr);
        if (!rx.converged || corr != err) {
            std::cerr << "[FAIL] Steane X recovery failed for qubit " << q << "\n";
            return false;
        }
        for (std::size_t i = 0; i < steane.num_qubits; ++i) res[i] = static_cast<Bit>(err[i] ^ corr[i]);
        if (CSSCode::has_logical_error(res, steane.lz)) return false;
    }

    const CSSCode bb72  = CSSCode::make_bb_72_12_6();
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    const bool bb72_ok  = bb72.verify_css_invariants(&reason);
    const bool bb144_ok = bb144.verify_css_invariants(&reason);
    if (!bb72_ok || !bb144_ok) {
        std::cerr << "[FAIL] BB CSS invariants: " << reason << "\n";
        return false;
    }

    std::cout << "[PASS] Built-in Steane [[7,1,3]] self-test: CSS invariants, "
              << "0-weight & all 7 single-qubit X/Z errors recovered with zero logical error.\n";
    std::cout << "[PASS] BB [[72,12,6]] & BB [[144,12,12]]: CSS commutativity (Hx*Hz^T==0) "
              << "and canonical symplectic Lx/Lz verified.\n";

    if (save_json) {
        const MemoryFootprint fp144 = RelayBPDecoder(bb144.hx, cfg).memory_footprint();
        std::ostringstream js;
        js << "{\n"
           << "  \"mode\": \"self_test\",\n"
           << "  \"passed\": true,\n"
           << "  \"steane_7_1_3\": \"PASS\",\n"
           << "  \"bb_72_12_6_css\": \"PASS\",\n"
           << "  \"bb_144_12_12_css\": \"PASS\",\n"
           << "  \"zero_alloc_verified\": false,\n"
           << "  \"bb144_hot_working_set_bytes\": " << fp144.hot_working_set_bytes << ",\n"
           << "  \"bb144_hot_cache_tier\": \"" << fp144.hot_cache_tier << "\"\n"
           << "}\n";
        save_json_file("selftest", js.str());
    }
    return true;
}

CSSCode load_builtin_code(const std::string& name) {
    if (name == "steane")   return CSSCode::make_steane_7_1_3();
    if (name == "surface3") return CSSCode::make_rotated_surface(3);
    if (name == "surface5") return CSSCode::make_rotated_surface(5);
    if (name == "bb72")     return CSSCode::make_bb_72_12_6();
    if (name == "bb144")    return CSSCode::make_bb_144_12_12();
    throw std::invalid_argument("Unknown code '" + name + "' (use steane, surface3, surface5, bb72, bb144)");
}

void export_bb_codes(const std::string& dir) {
    std::filesystem::create_directories(dir);
    auto save = [&](const CSSCode& c, const std::string& prefix) {
        c.hx_dense.save_csv(dir + "/" + prefix + "_hx.csv");
        c.hz_dense.save_csv(dir + "/" + prefix + "_hz.csv");
        c.lx.save_csv(dir + "/" + prefix + "_lx.csv");
        c.lz.save_csv(dir + "/" + prefix + "_lz.csv");
        std::cout << "Exported " << c.name << " (n=" << c.num_qubits
                  << ", mx=" << c.hx.num_checks() << ", mz=" << c.hz.num_checks()
                  << ", k=" << c.num_logicals << ") to " << dir << "/" << prefix << "_*.csv\n";
    };
    save(CSSCode::make_bb_72_12_6(), "bb72");
    save(CSSCode::make_bb_144_12_12(), "bb144");
}

void print_memory_report(bool save_json) {
    const std::vector<CSSCode> codes = {
        CSSCode::make_steane_7_1_3(),
        CSSCode::make_rotated_surface(3),
        CSSCode::make_rotated_surface(5),
        CSSCode::make_bb_72_12_6(),
        CSSCode::make_bb_144_12_12(),
    };
    DecoderConfig cfg{};

    std::cout << "\n=================================================================================================\n";
    std::cout << "Memory & Cache-Hierarchy Footprint Report (64B aligned hot arrays; L1<=32KB, L2<=512KB, L3<=16MB)\n";
    std::cout << "=================================================================================================\n";
    std::cout << std::left << std::setw(28) << "Code"
              << std::right << std::setw(10) << "Graph(B)"
              << std::setw(10) << "BP Hot(B)"
              << std::setw(10) << "S0 LUT(B)"
              << std::setw(10) << "S3 Scr(B)"
              << std::setw(11) << "Hot KB"
              << std::setw(9)  << "HotTier"
              << std::setw(11) << "Tot KB"
              << std::setw(9)  << "TotTier" << "\n";
    std::cout << "---------------------------------------------------------------------------------------------------\n";

    std::ostringstream js;
    js << "[\n";
    for (std::size_t i = 0; i < codes.size(); ++i) {
        const auto& c = codes[i];
        RelayBPDecoder dec(c.hx, cfg);
        const MemoryFootprint fp = dec.memory_footprint();
        const double hot_kb = static_cast<double>(fp.hot_working_set_bytes) / 1024.0;
        const double tot_kb = static_cast<double>(fp.total_working_set_bytes) / 1024.0;

        std::cout << std::left << std::setw(28) << c.name
                  << std::right << std::setw(10) << fp.tanner_csr_csc_bytes
                  << std::setw(10) << fp.bp_hot_bytes
                  << std::setw(10) << fp.stage0_lut_bytes
                  << std::setw(10) << fp.stage3_scratch_bytes
                  << std::setw(11) << std::fixed << std::setprecision(2) << hot_kb
                  << std::setw(9)  << fp.hot_cache_tier
                  << std::setw(11) << tot_kb
                  << std::setw(9)  << fp.total_cache_tier << "\n";

        js << "  {\n"
           << "    \"code\": \"" << c.name << "\",\n"
           << "    \"tanner_csr_csc_bytes\": " << fp.tanner_csr_csc_bytes << ",\n"
           << "    \"bp_hot_bytes\": " << fp.bp_hot_bytes << ",\n"
           << "    \"stage0_lut_bytes\": " << fp.stage0_lut_bytes << ",\n"
           << "    \"stage3_scratch_bytes\": " << fp.stage3_scratch_bytes << ",\n"
           << "    \"hot_working_set_bytes\": " << fp.hot_working_set_bytes << ",\n"
           << "    \"total_working_set_bytes\": " << fp.total_working_set_bytes << ",\n"
           << "    \"hot_cache_tier\": \"" << fp.hot_cache_tier << "\",\n"
           << "    \"total_cache_tier\": \"" << fp.total_cache_tier << "\"\n"
           << "  }" << (i + 1 < codes.size() ? "," : "") << "\n";
    }
    std::cout << "=================================================================================================\n";
    js << "]\n";
    if (save_json) save_json_file("memory_report", js.str());
}

std::string prompt_line(const std::string& label, const std::string& def = "") {
    std::cout << label;
    if (!def.empty()) std::cout << " [" << def << "]";
    std::cout << ": " << std::flush;
    std::string line;
    if (!std::getline(std::cin, line)) return def;
    // Trim leading/trailing whitespace
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return def;
    const auto last = line.find_last_not_of(" \t\r\n");
    return line.substr(first, last - first + 1);
}

int run_interactive_menu() {
    while (true) {
        std::cout
            << "\n=================================================================\n"
            << "  qLDPC 4-Stage Hybrid Fusion Decoder (Interactive CLI)\n"
            << "=================================================================\n"
            << "  [1] Run Self-Test (Steane [[7,1,3]] + BB72/BB144 CSS sanity)\n"
            << "  [2] Benchmark Built-In Code (steane / surface5 / bb72 / bb144)\n"
            << "  [3] Run Custom Parity-Check File (CSV / whitespace ASCII .txt)\n"
            << "  [4] Run Full 4-Stage Ablation Matrix (BB72 & BB144)\n"
            << "  [5] Show Memory & Cache Footprint Report (L1/L2/L3 fit)\n"
            << "  [6] Decode / Benchmark Stim .dem File (Circuit-Level Noise)\n"
            << "  [0] Exit\n"
            << "-----------------------------------------------------------------\n";

        const std::string choice = prompt_line("Select option", "0");
        if (choice == "0" || choice == "q" || choice == "exit") {
            std::cout << "Exiting.\n";
            return 0;
        }
        try {
            if (choice == "1") {
                run_builtin_self_test(/*save_json=*/true);
            } else if (choice == "2") {
                const std::string cname = prompt_line("Code (steane/surface3/surface5/bb72/bb144)", "bb144");
                const std::string noise = prompt_line("Noise model (depol/z)", "depol");
                const double p = std::stod(prompt_line("Physical error rate p", "0.03"));
                const std::size_t shots = std::stoull(prompt_line("Shots", "10000"));
                const std::uint64_t seed = std::stoull(prompt_line("Seed", "0xc0dec0fe12345678"), nullptr, 0);

                CSSCode code = load_builtin_code(cname);
                BenchmarkOptions opts{};
                opts.shots = shots;
                opts.error_rate_p = p;
                opts.seed = seed;
                opts.noise_model = (noise == "z") ? NoiseModel::IndependentZ : NoiseModel::Depolarizing;
                const BenchmarkReport rep = run_benchmark(code, opts);
                print_benchmark_report(rep, std::cout);

                std::ostringstream js;
                print_benchmark_json(rep, js);
                save_json_file(cname + "_bench", js.str());
            } else if (choice == "3") {
                std::cout << "\nAccepted matrix formats for Hx, Hz, Lx, Lz:\n"
                          << "  - CSV files (.csv): comma-separated 0/1 rows\n"
                          << "  - ASCII text (.txt): space/tab-separated or contiguous 0/1 strings\n"
                          << "  - Lines starting with '#' and blank lines are ignored.\n\n";
                const std::string hx = prompt_line("Path to Hx", "data/surface_d3_hx.csv");
                const std::string hz = prompt_line("Path to Hz", "data/surface_d3_hz.csv");
                const std::string lx = prompt_line("Path to Lx", "data/surface_d3_lx.csv");
                const std::string lz = prompt_line("Path to Lz", "data/surface_d3_lz.csv");
                const double p = std::stod(prompt_line("Physical error rate p", "0.04"));
                const std::size_t shots = std::stoull(prompt_line("Shots", "10000"));

                CSSCode code = CSSCode::load_from_files("CustomCSS", hx, hz, lx, lz);
                BenchmarkOptions opts{};
                opts.shots = shots;
                opts.error_rate_p = p;
                opts.noise_model = NoiseModel::Depolarizing;
                const BenchmarkReport rep = run_benchmark(code, opts);
                print_benchmark_report(rep, std::cout);

                std::ostringstream js;
                print_benchmark_json(rep, js);
                save_json_file("custom_css", js.str());
            } else if (choice == "4") {
                const std::size_t max_shots = std::stoull(prompt_line("Max shots per (code, p)", "10000"));
                const std::size_t max_errs  = std::stoull(prompt_line("Early stop frame errors", "100"));
                const std::vector<double> ps = {0.001, 0.005, 0.01, 0.03};
                const std::vector<CSSCode> codes = {CSSCode::make_bb_72_12_6(), CSSCode::make_bb_144_12_12()};
                DecoderConfig cfg{};
                std::vector<BenchmarkReport> all_reports;
                for (const auto& c : codes) {
                    for (double p : ps) {
                        const auto res = run_ablation(c, p, max_shots, max_errs, 0xC0DEC0FE12345678ULL, cfg);
                        print_ablation_table(res, std::cout);
                        all_reports.insert(all_reports.end(), res.begin(), res.end());
                    }
                }
                std::ostringstream js;
                print_ablation_json(all_reports, js);
                save_json_file("ablate_bb72_bb144", js.str());
            } else if (choice == "5") {
                print_memory_report(/*save_json=*/true);
            } else if (choice == "6") {
                std::cout << "\nStim Detector Error Model (.dem) circuit-level decoding:\n"
                          << "  - Auto-parses error(p) D.. L.. (^ separators), shift_detectors, repeat N { ... }\n"
                          << "  - Uses exact non-uniform per-mechanism LLRs log((1-p_j)/p_j) across all 4 stages.\n\n";
                const std::string dem_path = prompt_line("Path to .dem file", "data/rotated_surface_d5_r5.dem");
                const std::size_t shots = std::stoull(prompt_line("Shots", "10000"));
                const std::uint64_t seed = std::stoull(prompt_line("Seed", "0xc0dec0fe12345678"), nullptr, 0);

                const StimDEM dem = StimDEM::load_file(dem_path);
                std::cout << "Loaded DEM: " << dem.num_detectors << " detectors, "
                          << dem.num_mechanisms << " merged mechanisms, "
                          << dem.num_observables << " observables.\n";
                BenchmarkOptions opts{};
                opts.shots = shots;
                opts.seed  = seed;
                const BenchmarkReport rep = run_dem_benchmark(dem, opts);
                print_benchmark_report(rep, std::cout);

                std::ostringstream js;
                print_benchmark_json(rep, js);
                const std::string stem = std::filesystem::path(dem_path).stem().string();
                save_json_file("dem_" + stem, js.str());
            } else {
                std::cout << "Invalid option. Enter 0-6.\n";
            }
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
        }
    }
}

int decode_stdin_graph(const TannerGraph& graph,
                       std::span<const Scalar> priors,
                       const DecoderConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    RelayBPDecoder dec(graph, cfg);
    const std::size_t n = graph.num_vars();
    const std::size_t m = graph.num_checks();
    std::vector<Bit> syn(m, 0);
    std::vector<Bit> corr(n, 0);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::size_t idx = 0;
        for (char ch : line) {
            if ((ch == '0' || ch == '1') && idx < m) {
                syn[idx++] = static_cast<Bit>(ch - '0');
            }
        }
        if (idx != m) {
            std::cerr << "Error: stdin syndrome length " << idx << " != expected " << m << "\n";
            return 1;
        }
        const auto t0 = Clock::now();
        const DecodeResult r = dec.decode(syn, priors, corr);
        const auto t1 = Clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        std::cout << "{\"conv\":" << (r.converged ? 1 : 0)
                  << ",\"stage\":" << static_cast<int>(r.stage)
                  << ",\"iters\":" << r.total_iters
                  << ",\"us\":" << us
                  << ",\"corr\":\"";
        for (std::size_t q = 0; q < n; ++q) std::cout << static_cast<char>('0' + (corr[q] & 1u));
        std::cout << "\"}\n";
    }
    return 0;
}

int decode_stdin_batch(const CSSCode& code, const DecoderConfig& cfg, double p_channel) {
    const std::vector<Scalar> priors(code.num_qubits, RelayBPDecoder::prob_to_llr(p_channel, cfg.stage1.llr_clip));
    return decode_stdin_graph(code.hx, priors, cfg);
}

int run_batch_b8_mode(const StimDEM& dem,
                      const BenchmarkOptions& opts,
                      const std::string& dets_b8_path,
                      const std::string& obs_b8_path,
                      const std::string& out_b8_path,
                      const std::string& gen_prefix,
                      std::size_t window_size,
                      std::size_t commit_size,
                      std::size_t num_rounds,
                      int num_threads,
                      bool json_out,
                      bool save_json) {
    B8Table dets;
    B8Table obs_actual;
    bool have_obs = false;

    if (!dets_b8_path.empty()) {
        dets = B8Table::load_file(dets_b8_path, dem.num_detectors, opts.shots);
        if (!obs_b8_path.empty()) {
            obs_actual = B8Table::load_file(obs_b8_path, dem.num_observables, dets.num_shots);
            if (obs_actual.num_shots != dets.num_shots) {
                throw std::runtime_error("Shot count mismatch between --dets-b8 and --obs-b8");
            }
            have_obs = (dem.num_observables > 0);
        }
    } else {
        const std::size_t n_shots = (opts.shots > 0) ? opts.shots : 10000;
        B8Table::sample_dem_to_b8(dem, n_shots, opts.seed, dets, obs_actual);
        have_obs = (dem.num_observables > 0);
        if (!gen_prefix.empty()) {
            dets.save_file(gen_prefix + ".dets.b8");
            obs_actual.save_file(gen_prefix + ".obs.b8");
            std::cout << "Saved sampled .b8 streams -> " << gen_prefix << ".dets.b8 / .obs.b8\n";
        }
    }

    const std::size_t n_shots = dets.num_shots;
    const std::size_t nd = dem.num_detectors;
    const std::size_t nm = dem.num_mechanisms;
    const std::size_t no = dem.num_observables;

    B8Table obs_pred = B8Table::allocate(n_shots, no);

    // Precompute flat mechanism -> observable CSR-like map for full-graph mode.
    std::vector<Index> obs_ptr(nm + 1u, 0u);
    std::vector<Index> obs_idx;
    if (window_size == 0) {
        for (std::size_t j = 0; j < nm; ++j) {
            Index cnt = 0;
            for (std::size_t r = 0; r < no; ++r) {
                if (dem.l.at(r, j) & 1u) ++cnt;
            }
            obs_ptr[j + 1u] = obs_ptr[j] + cnt;
        }
        obs_idx.reserve(obs_ptr[nm]);
        for (std::size_t j = 0; j < nm; ++j) {
            for (std::size_t r = 0; r < no; ++r) {
                if (dem.l.at(r, j) & 1u) obs_idx.push_back(static_cast<Index>(r));
            }
        }
    }

    std::size_t eff_threads = 1u;
    if (num_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        eff_threads = (hw > 0u) ? static_cast<std::size_t>(hw) : 1u;
    } else {
        eff_threads = static_cast<std::size_t>(num_threads);
    }
    if (n_shots > 0) eff_threads = std::min<std::size_t>(eff_threads, n_shots);
    if (eff_threads == 0) eff_threads = 1u;

    const std::size_t eff_w_req = window_size;
    const std::size_t eff_c_req = (commit_size > 0) ? commit_size : std::max<std::size_t>(1u, window_size / 2u);
    std::size_t num_windows = 1;
    std::size_t eff_w = 0, eff_c = 0;

    // 64-byte aligned false-sharing-padded worker workspace (one per thread, allocated BEFORE timing).
    struct alignas(64) BatchWorker {
        std::unique_ptr<RelayBPDecoder>       full_dec;
        std::unique_ptr<SlidingWindowDecoder> win_dec;
        std::vector<Bit>                      syn_buf;
        std::vector<Bit>                      corr_buf;
        std::vector<Bit>                      obs_buf;
        std::vector<Bit>                      obs_gt_buf;
        std::size_t                           conv_cnt = 0;
        std::size_t                           log_errs = 0;
        std::size_t                           begin_s  = 0;
        std::size_t                           end_s    = 0;
    };

    const bool record_lat = (eff_threads == 1u);
    std::vector<double> lat_us;
    if (record_lat) lat_us.reserve(n_shots);
    else lat_us.resize(n_shots, 0.0);

    std::vector<std::unique_ptr<BatchWorker>> workers;
    workers.reserve(eff_threads);
    for (std::size_t t = 0; t < eff_threads; ++t) {
        auto w = std::make_unique<BatchWorker>();
        w->syn_buf.assign(nd, 0u);
        w->corr_buf.assign(nm, 0u);
        w->obs_buf.assign(no, 0u);
        w->obs_gt_buf.assign(no, 0u);
        if (window_size > 0) {
            w->win_dec = std::make_unique<SlidingWindowDecoder>(dem, eff_w_req, eff_c_req, opts.decoder);
            if (t == 0) {
                num_windows = w->win_dec->num_windows();
                eff_w = w->win_dec->window_size();
                eff_c = w->win_dec->commit_size();
            }
        } else {
            w->full_dec = std::make_unique<RelayBPDecoder>(dem.h, opts.decoder);
            if (no > 0u) {
                w->full_dec->set_observable_csr(no, obs_ptr, obs_idx);
            }
        }
        workers.push_back(std::move(w));
    }

    // Warmup on worker 0 without timing.
    const std::size_t warmup = std::min<std::size_t>(opts.warmup_shots, n_shots);
    for (std::size_t s = 0; s < warmup; ++s) {
        b8_unpack_shot(dets.shot(s), nd, workers[0]->syn_buf);
        if (workers[0]->win_dec) (void)workers[0]->win_dec->decode(workers[0]->syn_buf, workers[0]->obs_buf);
        else (void)workers[0]->full_dec->decode(workers[0]->syn_buf, dem.prior_llrs, workers[0]->corr_buf);
    }

    // Partition shot ranges across workers cleanly.
    const std::size_t base_chunk = (eff_threads > 0) ? (n_shots / eff_threads) : n_shots;
    const std::size_t rem        = (eff_threads > 0) ? (n_shots % eff_threads) : 0u;
    std::size_t cursor = 0;
    for (std::size_t t = 0; t < eff_threads; ++t) {
        const std::size_t len = base_chunk + (t < rem ? 1u : 0u);
        workers[t]->begin_s = cursor;
        workers[t]->end_s   = cursor + len;
        cursor += len;
    }

    const std::uint64_t base_seed = opts.decoder.relay.seed;
    constexpr std::uint64_t kSeedSalt = 0x9E3779B97F4A7C15ULL;

    auto run_worker = [&](BatchWorker& w) noexcept {
        std::size_t l_conv = 0;
        std::size_t l_errs = 0;
        for (std::size_t s = w.begin_s; s < w.end_s; ++s) {
            b8_unpack_shot(dets.shot(s), nd, w.syn_buf);
            const std::uint64_t s_seed = (opts.decoder.accuracy_mode || opts.decoder.ensemble_size > 1u || opts.decoder.enable_feed)
                ? base_seed
                : (base_seed ^ (static_cast<std::uint64_t>(s) * kSeedSalt));
            if (w.win_dec) w.win_dec->reseed(s_seed);
            else w.full_dec->reseed(s_seed);

            const auto t0 = std::chrono::steady_clock::now();
            bool conv = false;
            if (w.win_dec) {
                const SlidingWindowResult wr = w.win_dec->decode(w.syn_buf, w.obs_buf);
                conv = wr.converged;
            } else {
                const DecodeResult dr = w.full_dec->decode(w.syn_buf, dem.prior_llrs, w.corr_buf);
                conv = dr.converged;
                if (no > 0) {
                    std::fill_n(w.obs_buf.data(), no, Bit{0});
                    for (std::size_t j = 0; j < nm; ++j) {
                        if (w.corr_buf[j] & 1u) {
                            for (Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                                w.obs_buf[obs_idx[k]] ^= 1u;
                            }
                        }
                    }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (record_lat) lat_us.push_back(us);
            else lat_us[s] = us;

            if (conv) ++l_conv;
            if (no > 0) b8_pack_shot(w.obs_buf, obs_pred.shot_mut(s));

            if (have_obs) {
                bool mismatch = !conv;
                if (!mismatch) {
                    b8_unpack_shot(obs_actual.shot(s), no, w.obs_gt_buf);
                    for (std::size_t r = 0; r < no; ++r) {
                        if ((w.obs_buf[r] ^ w.obs_gt_buf[r]) & 1u) {
                            mismatch = true;
                            break;
                        }
                    }
                }
                if (mismatch) ++l_errs;
            } else if (!conv) {
                ++l_errs;
            }
        }
        w.conv_cnt = l_conv;
        w.log_errs = l_errs;
    };

    const auto wall_t0 = std::chrono::steady_clock::now();
    if (eff_threads == 1u) {
        run_worker(*workers[0]);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(eff_threads - 1u);
        for (std::size_t t = 1; t < eff_threads; ++t) {
            BatchWorker* wp = workers[t].get();
            threads.emplace_back([&run_worker, wp]() { run_worker(*wp); });
        }
        run_worker(*workers[0]);
        for (std::thread& th : threads) th.join();
    }
    const auto wall_t1 = std::chrono::steady_clock::now();

    std::size_t conv_cnt = 0;
    std::size_t log_errs = 0;
    for (const auto& w : workers) {
        conv_cnt += w->conv_cnt;
        log_errs += w->log_errs;
    }

    const double wall_sec = std::max(1e-9, std::chrono::duration<double>(wall_t1 - wall_t0).count());
    const double shots_per_sec = static_cast<double>(n_shots) / wall_sec;

    if (!out_b8_path.empty()) {
        obs_pred.save_file(out_b8_path);
    }

    const LatencySummary lat = summarize_latencies(lat_us);
    const double conv_pct = (n_shots > 0) ? (100.0 * static_cast<double>(conv_cnt) / static_cast<double>(n_shots)) : 0.0;
    const double ler = (n_shots > 0) ? (static_cast<double>(log_errs) / static_cast<double>(n_shots)) : 0.0;
    const ConfidenceInterval ci = wilson_interval(log_errs, n_shots, 1.959963984540054);
    const double ler_round = (num_rounds > 0 && ler < 1.0)
        ? (1.0 - std::pow(1.0 - ler, 1.0 / static_cast<double>(num_rounds)))
        : (num_rounds > 0 ? 1.0 : 0.0);

    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\n"
       << "  \"mode\": \"batch_b8\",\n"
       << "  \"version\": \"7.1.1\",\n"
       << "  \"simd_isa\": \"" << simd::isa_name() << "\",\n"
       << "  \"threads\": " << eff_threads << ",\n"
       << "  \"dem\": \"" << json_escape(dem.name) << "\",\n"
       << "  \"detectors\": " << nd << ",\n"
       << "  \"mechanisms\": " << nm << ",\n"
       << "  \"observables\": " << no << ",\n"
       << "  \"window_size\": " << eff_w << ",\n"
       << "  \"commit_size\": " << eff_c << ",\n"
       << "  \"num_windows\": " << num_windows << ",\n"
       << "  \"shots\": " << n_shots << ",\n"
       << "  \"wall_sec\": " << wall_sec << ",\n"
       << "  \"shots_per_sec\": " << std::setprecision(2) << shots_per_sec << ",\n"
       << std::setprecision(6)
       << "  \"convergence_pct\": " << conv_pct << ",\n"
       << "  \"logical_errors\": " << log_errs << ",\n"
       << "  \"ler_per_shot\": " << ler << ",\n"
       << "  \"wilson_95_ci\": [" << ci.lower << ", " << ci.upper << "],\n"
       << "  \"num_rounds\": " << num_rounds << ",\n"
       << "  \"ler_per_round\": " << ler_round << ",\n"
       << std::setprecision(3)
       << "  \"latency_us\": {\n"
       << "    \"avg\": " << lat.avg_us << ", \"min\": " << lat.min_us << ", \"p50\": " << lat.p50_us
       << ", \"p95\": " << lat.p95_us << ", \"p99\": " << lat.p99_us
       << ", \"p999\": " << lat.p999_us << ", \"max\": " << lat.max_us << "\n"
       << "  }\n"
       << "}\n";

    if (json_out) {
        std::cout << js.str();
    } else {
        std::cout << "=================================================================\n"
                  << "qLDPC-Fusion v7.1.1 Stim .b8 Batch Benchmark\n"
                  << "=================================================================\n"
                  << "DEM               : " << dem.name << " (det=" << nd << ", mech=" << nm << ", obs=" << no << ")\n"
                  << "Engine            : SIMD=" << simd::isa_name() << " | threads=" << eff_threads
                  << " | bp=" << (opts.decoder.stage1.schedule == BPSchedule::Layered ? "layered" : "flooding") << "\n"
                  << "Mode              : "
                  << (window_size > 0
                        ? ("sliding-window W=" + std::to_string(eff_w) + " C=" + std::to_string(eff_c) +
                           " (" + std::to_string(num_windows) + " windows)")
                        : std::string("full-graph")) << "\n"
                  << "Shots Decoded     : " << n_shots << " | Wall: " << std::fixed << std::setprecision(4) << wall_sec
                  << " s | Throughput: " << std::setprecision(1) << shots_per_sec << " shots/s\n"
                  << "Convergence Rate  : " << std::setprecision(3) << conv_pct << "% (" << conv_cnt << "/" << n_shots << ")\n"
                  << "Logical Error Rate: " << std::setprecision(6) << ler << " (" << log_errs << "/" << n_shots
                  << ") | Wilson 95% CI: [" << ci.lower << ", " << ci.upper << "]\n";
        if (num_rounds > 0) {
            std::cout << "Per-Round LER     : " << std::setprecision(6) << ler_round
                      << " (rounds=" << num_rounds << ")\n";
        }
        std::cout << "Latency (us/shot) : avg=" << std::setprecision(3) << lat.avg_us
                  << "  min=" << lat.min_us << "  p50=" << lat.p50_us << "\n"
                  << "                    p95=" << lat.p95_us << "  p99=" << lat.p99_us
                  << "  p99.9=" << lat.p999_us << "  max=" << lat.max_us << "\n"
                  << "=================================================================\n";
    }
    if (save_json) {
        const std::string stem = std::filesystem::path(dem.name).stem().string();
        save_json_file(window_size > 0 ? ("batch_b8_win_" + stem) : ("batch_b8_" + stem), js.str());
    }
    return 0;
}

std::string require_arg(int& i, int argc, char** argv, const char* flag) {
    if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
    return argv[++i];
}

} // namespace

int main(int argc, char** argv) {
    try {
        // Default Rudra-style interactive CLI when invoked with no flags.
        if (argc == 1) {
            return run_interactive_menu();
        }

        std::string code_name = "steane";
        std::string hx_path, hz_path, lx_path, lz_path;
        std::string dem_path;
        std::string dets_b8_path, obs_b8_path, out_b8_path, gen_b8_prefix;
        std::string export_dir;
        std::size_t window_size = 0;
        std::size_t commit_size = 0;
        std::size_t num_rounds  = 0;
        int num_threads         = 1;
        bool batch_b8         = false;
        bool self_test        = false;
        bool json_out         = false;
        bool save_json        = false;
        bool ablate           = false;
        bool decode_stdin     = false;
        bool mem_report       = false;
        bool custom_code_flag = false;
        bool seed_flag        = false;

        BenchmarkOptions opts{};

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
            else if (arg == "--self-test")     self_test = true;
            else if (arg == "--memory-report") mem_report = true;
            else if (arg == "--json")          json_out = true;
            else if (arg == "--save-json")     save_json = true;
            else if (arg == "--ablate")        ablate = true;
            else if (arg == "--decode-stdin")  decode_stdin = true;
            else if (arg == "--export-bb")     export_dir = require_arg(i, argc, argv, "--export-bb");
            else if (arg == "--code") {
                code_name = require_arg(i, argc, argv, "--code");
                custom_code_flag = true;
            }
            else if (arg == "--hx") hx_path = require_arg(i, argc, argv, "--hx");
            else if (arg == "--hz") hz_path = require_arg(i, argc, argv, "--hz");
            else if (arg == "--lx") lx_path = require_arg(i, argc, argv, "--lx");
            else if (arg == "--lz") lz_path = require_arg(i, argc, argv, "--lz");
            else if (arg == "--dem") dem_path = require_arg(i, argc, argv, "--dem");
            else if (arg == "--batch-b8")      batch_b8 = true;
            else if (arg == "--threads")       num_threads = parse_threads_cli(require_arg(i, argc, argv, "--threads"));
            else if (arg == "--dets-b8")       dets_b8_path = require_arg(i, argc, argv, "--dets-b8");
            else if (arg == "--obs-b8")        obs_b8_path = require_arg(i, argc, argv, "--obs-b8");
            else if (arg == "--out-b8")        out_b8_path = require_arg(i, argc, argv, "--out-b8");
            else if (arg == "--gen-b8-prefix") gen_b8_prefix = require_arg(i, argc, argv, "--gen-b8-prefix");
            else if (arg == "--num-rounds")    num_rounds = parse_u64_cli(require_arg(i, argc, argv, "--num-rounds"), "--num-rounds");
            else if (arg == "--window-size")   window_size = parse_u64_cli(require_arg(i, argc, argv, "--window-size"), "--window-size");
            else if (arg == "--commit-size")   commit_size = parse_u64_cli(require_arg(i, argc, argv, "--commit-size"), "--commit-size");
            else if (arg == "--noise") {
                const std::string m = require_arg(i, argc, argv, "--noise");
                if (m == "depol" || m == "depolarizing") opts.noise_model = NoiseModel::Depolarizing;
                else if (m == "z" || m == "indep-z") opts.noise_model = NoiseModel::IndependentZ;
                else throw std::invalid_argument("Unknown noise model: " + m);
            }
            else if (arg == "--stage0")           opts.decoder.stage0.enabled = true;
            else if (arg == "--no-stage0")        opts.decoder.stage0.enabled = false;
            else if (arg == "--s0-hint")          opts.decoder.stage0.local_llr_hint = true;
            else if (arg == "--s0-hint-strength") opts.decoder.stage0.hint_strength = std::stod(require_arg(i, argc, argv, "--s0-hint-strength"));
            else if (arg == "--layered") {
                opts.decoder.stage1.schedule = BPSchedule::Layered;
                opts.decoder.relay.schedule  = BPSchedule::Layered;
            }
            else if (arg == "--flooding") {
                opts.decoder.stage1.schedule = BPSchedule::Flooding;
                opts.decoder.relay.schedule  = BPSchedule::Flooding;
            }
            else if (arg == "--schedule") {
                const std::string sc = require_arg(i, argc, argv, "--schedule");
                if (sc == "layered") {
                    opts.decoder.stage1.schedule = BPSchedule::Layered;
                    opts.decoder.relay.schedule  = BPSchedule::Layered;
                } else if (sc == "flooding") {
                    opts.decoder.stage1.schedule = BPSchedule::Flooding;
                    opts.decoder.relay.schedule  = BPSchedule::Flooding;
                } else {
                    throw std::invalid_argument("Unknown BP schedule: " + sc + " (use layered or flooding)");
                }
            }
            else if (arg == "--stage1-iter")        opts.decoder.stage1.max_iter = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--stage1-iter")));
            else if (arg == "--stage1-stall-limit") opts.decoder.stage1.stall_limit = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--stage1-stall-limit")));
            else if (arg == "--adaptive-alpha") {
                opts.decoder.stage1.adaptive_alpha = true;
                opts.decoder.relay.adaptive_alpha  = true;
            }
            else if (arg == "--alpha") {
                const double a = std::stod(require_arg(i, argc, argv, "--alpha"));
                opts.decoder.stage1.fixed_alpha    = a;
                opts.decoder.stage1.adaptive_alpha = false;
                opts.decoder.relay.fixed_alpha     = a;
                opts.decoder.relay.adaptive_alpha  = false;
            }
            else if (arg == "--llr-clip") {
                const double c = std::stod(require_arg(i, argc, argv, "--llr-clip"));
                opts.decoder.stage1.llr_clip = c;
                opts.decoder.relay.llr_clip  = c;
            }
            else if (arg == "--relay")        opts.decoder.relay.enabled = true;
            else if (arg == "--no-relay")     opts.decoder.relay.enabled = false;
            else if (arg == "--pre-iter")           opts.decoder.relay.pre_iter = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--pre-iter")));
            else if (arg == "--num-sets") {
                opts.decoder.relay.num_sets = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--num-sets")));
                opts.decoder.relay.adaptive_budget = false;
            }
            else if (arg == "--adaptive-budget")    opts.decoder.relay.adaptive_budget = true;
            else if (arg == "--no-adaptive-budget") {
                opts.decoder.relay.adaptive_budget = false;
                opts.decoder.relay.leg_stagnation_limit = 0;
            }
            else if (arg == "--leg-stag-limit")     opts.decoder.relay.leg_stagnation_limit = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--leg-stag-limit")));
            else if (arg == "--set-max-iter")       opts.decoder.relay.set_max_iter = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--set-max-iter")));
            else if (arg == "--gamma0")       opts.decoder.relay.gamma0 = std::stod(require_arg(i, argc, argv, "--gamma0"));
            else if (arg == "--gamma-min")    opts.decoder.relay.gamma_min = std::stod(require_arg(i, argc, argv, "--gamma-min"));
            else if (arg == "--gamma-max")    opts.decoder.relay.gamma_max = std::stod(require_arg(i, argc, argv, "--gamma-max"));
            else if (arg == "--stop-nconv")   opts.decoder.relay.stop_nconv = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--stop-nconv")));
            else if (arg == "--stall-limit")  opts.decoder.relay.stall_limit = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--stall-limit")));
            else if (arg == "--stage3")       opts.decoder.stage3.enabled = true;
            else if (arg == "--no-stage3")    opts.decoder.stage3.enabled = false;
            else if (arg == "--no-bitflip")   opts.decoder.stage3.enable_bitflip = false;
            else if (arg == "--no-osd")       opts.decoder.stage3.enable_cluster_osd = false;
            else if (arg == "--osd-cs")         opts.decoder.stage3.osd_cs_order = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--osd-cs")));
            else if (arg == "--ensemble-size")  opts.decoder.ensemble_size = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--ensemble-size")));
            else if (arg == "--ensemble-delta") opts.decoder.ensemble_delta = std::stod(require_arg(i, argc, argv, "--ensemble-delta"));
            else if (arg == "--coset-voting")   opts.decoder.coset_marginalization = true;
            else if (arg == "--no-coset-voting") opts.decoder.coset_marginalization = false;
            else if (arg == "--consensus-stop")   opts.decoder.consensus_early_stop = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--consensus-stop")));
            else if (arg == "--race-slice")       opts.decoder.race_slice_legs = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--race-slice")));
            else if (arg == "--conf-max-cluster") opts.decoder.confidence_max_cluster = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--conf-max-cluster")));
            else if (arg == "--conf-min-margin")  opts.decoder.confidence_min_margin = std::stod(require_arg(i, argc, argv, "--conf-min-margin"));
            else if (arg == "--astar-beam")       opts.decoder.stage3.astar_beam_width = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--astar-beam")));
            else if (arg == "--astar-max-exp")    opts.decoder.stage3.astar_max_expansions = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--astar-max-exp")));
            else if (arg == "--feed")               opts.decoder.enable_feed = true;
            else if (arg == "--feed-light-descent") opts.decoder.feed_light_descent = true;
            else if (arg == "--feed-runs")          opts.decoder.feed_runs = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--feed-runs")));
            else if (arg == "--feed-osd-topk")      opts.decoder.feed_osd_topk = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--feed-osd-topk")));
            else if (arg == "--feed-votes")         opts.decoder.feed_votes = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--feed-votes")));
            else if (arg == "--bitflip-k")        opts.decoder.stage3.bitflip_top_k = static_cast<std::uint32_t>(std::stoul(require_arg(i, argc, argv, "--bitflip-k")));
            else if (arg == "--accuracy-mode")    opts.decoder.accuracy_mode = true;
            else if (arg == "--preset") {
                const std::string preset = require_arg(i, argc, argv, "--preset");
                if (preset == "fast") {
                    opts.decoder = DecoderConfig{};
                    opts.decoder.coset_marginalization   = false;
                    opts.decoder.consensus_early_stop    = 0u;
                    opts.decoder.race_slice_legs         = 0u;
                    opts.decoder.confidence_max_cluster  = 0u;
                    opts.decoder.confidence_min_margin   = 0.0;
                    opts.decoder.stage3.astar_beam_width = 0u;
                    opts.decoder.stage3.astar_max_expansions = 128u;
                    opts.decoder.enable_feed             = false;
                    opts.decoder.feed_light_descent      = false;
                } else if (preset == "feed") {
                    opts.decoder                             = DecoderConfig{};
                    opts.decoder.enable_feed                 = true;
                    opts.decoder.feed_light_descent          = false;
                    opts.decoder.feed_votes                  = 3u;
                    opts.decoder.accuracy_mode               = true;
                    opts.decoder.stage1.schedule             = BPSchedule::Flooding;
                    opts.decoder.relay.schedule              = BPSchedule::Flooding;
                    opts.decoder.stage1.adaptive_alpha       = false;
                    opts.decoder.stage1.fixed_alpha          = 1.0;
                    opts.decoder.relay.adaptive_budget       = false;
                    opts.decoder.relay.adaptive_alpha        = false;
                    opts.decoder.relay.fixed_alpha           = 1.0;
                    opts.decoder.ensemble_size               = 2u;
                    opts.decoder.ensemble_delta              = 1e-4;
                    opts.decoder.race_slice_legs             = 4u;
                    opts.decoder.relay.enabled               = true;
                    opts.decoder.relay.pre_iter              = 20u;
                    opts.decoder.relay.num_sets              = 20u;
                    opts.decoder.relay.set_max_iter          = 25u;
                    opts.decoder.relay.gamma0                = 0.10;
                    opts.decoder.relay.gamma_min             = -0.199;
                    opts.decoder.relay.gamma_max             = 0.456;
                    opts.decoder.relay.stop_nconv            = 3u;
                    opts.decoder.relay.leg_stagnation_limit  = 20u;
                    opts.decoder.coset_marginalization       = true;
                    opts.decoder.consensus_early_stop        = 2u;
                    opts.decoder.stage3.osd_cs_order         = 4u;
                    opts.decoder.stage3.astar_beam_width     = 16u;
                    opts.decoder.stage3.astar_max_expansions = 128u;
                } else if (preset == "realtime") {
                    opts.decoder                             = DecoderConfig{};
                    opts.decoder.enable_feed                 = false;
                    opts.decoder.feed_light_descent          = true;
                    opts.decoder.accuracy_mode               = true;
                    opts.decoder.stage1.schedule             = BPSchedule::Flooding;
                    opts.decoder.relay.schedule              = BPSchedule::Flooding;
                    opts.decoder.stage1.adaptive_alpha       = false;
                    opts.decoder.stage1.fixed_alpha          = 1.0;
                    opts.decoder.relay.adaptive_budget       = false;
                    opts.decoder.relay.adaptive_alpha        = false;
                    opts.decoder.relay.fixed_alpha           = 1.0;
                    opts.decoder.ensemble_size               = 2u;
                    opts.decoder.ensemble_delta              = 1e-4;
                    opts.decoder.race_slice_legs             = 5u;
                    opts.decoder.relay.pre_iter              = 30u;
                    opts.decoder.relay.num_sets              = 35u;
                    opts.decoder.relay.set_max_iter          = 30u;
                    opts.decoder.relay.gamma0                = 0.10;
                    opts.decoder.relay.gamma_min             = -0.199;
                    opts.decoder.relay.gamma_max             = 0.456;
                    opts.decoder.relay.stop_nconv            = 5u;
                    opts.decoder.relay.leg_stagnation_limit  = 35u;
                    opts.decoder.stage3.osd_cs_order         = 4u;
                    opts.decoder.coset_marginalization       = true;
                    opts.decoder.consensus_early_stop        = 2u;
                    opts.decoder.confidence_max_cluster      = 2u;
                    opts.decoder.confidence_min_margin       = 4.0;
                    opts.decoder.stage3.astar_beam_width     = 16u;
                    opts.decoder.stage3.astar_max_expansions = 128u;
                } else if (preset == "challenge") {
                    opts.decoder                             = DecoderConfig{};
                    opts.decoder.enable_feed                 = true;
                    opts.decoder.feed_light_descent          = false;
                    opts.decoder.feed_votes                  = 5u;
                    opts.decoder.accuracy_mode               = true;
                    opts.decoder.stage1.schedule             = BPSchedule::Flooding;
                    opts.decoder.relay.schedule              = BPSchedule::Flooding;
                    opts.decoder.stage1.adaptive_alpha       = false;
                    opts.decoder.stage1.fixed_alpha          = 1.0;
                    opts.decoder.relay.adaptive_budget       = false;
                    opts.decoder.relay.adaptive_alpha        = false;
                    opts.decoder.relay.fixed_alpha           = 1.0;
                    opts.decoder.ensemble_size               = 4u;
                    opts.decoder.ensemble_delta              = 1e-4;
                    opts.decoder.race_slice_legs             = 5u;
                    opts.decoder.relay.enabled               = true;
                    opts.decoder.relay.pre_iter              = 40u;
                    opts.decoder.relay.num_sets              = 60u;
                    opts.decoder.relay.set_max_iter          = 40u;
                    opts.decoder.relay.gamma0                = 0.10;
                    opts.decoder.relay.gamma_min             = -0.199;
                    opts.decoder.relay.gamma_max             = 0.456;
                    opts.decoder.relay.stop_nconv            = 10u;
                    opts.decoder.relay.leg_stagnation_limit  = 60u;
                    opts.decoder.coset_marginalization       = true;
                    opts.decoder.consensus_early_stop        = 2u;
                    opts.decoder.stage3.osd_cs_order         = 4u;
                    opts.decoder.stage3.astar_beam_width     = 16u;
                    opts.decoder.stage3.astar_max_expansions = 128u;
                } else if (preset == "nuclear") {
                    opts.decoder                             = DecoderConfig{};
                    opts.decoder.enable_feed                 = true;
                    opts.decoder.feed_light_descent          = false;
                    opts.decoder.feed_votes                  = 7u;
                    opts.decoder.accuracy_mode               = true;
                    opts.decoder.stage1.schedule             = BPSchedule::Flooding;
                    opts.decoder.relay.schedule              = BPSchedule::Flooding;
                    opts.decoder.stage1.adaptive_alpha       = false;
                    opts.decoder.stage1.fixed_alpha          = 1.0;
                    opts.decoder.relay.adaptive_budget       = false;
                    opts.decoder.relay.adaptive_alpha        = false;
                    opts.decoder.relay.fixed_alpha           = 1.0;
                    opts.decoder.ensemble_size               = 8u;
                    opts.decoder.ensemble_delta              = 1e-4;
                    opts.decoder.race_slice_legs             = 8u;
                    opts.decoder.relay.enabled               = true;
                    opts.decoder.relay.pre_iter              = 60u;
                    opts.decoder.relay.num_sets              = 120u;
                    opts.decoder.relay.set_max_iter          = 50u;
                    opts.decoder.relay.gamma0                = 0.10;
                    opts.decoder.relay.gamma_min             = -0.199;
                    opts.decoder.relay.gamma_max             = 0.456;
                    opts.decoder.relay.stop_nconv            = 15u;
                    opts.decoder.relay.leg_stagnation_limit  = 120u;
                    opts.decoder.coset_marginalization       = true;
                    opts.decoder.consensus_early_stop        = 3u;
                    opts.decoder.stage3.osd_cs_order         = 7u;
                    opts.decoder.stage3.astar_beam_width     = 32u;
                    opts.decoder.stage3.astar_max_expansions = 128u;
                } else {
                    throw std::invalid_argument("Unknown preset: " + preset + " (use fast, feed, realtime, challenge, or nuclear)");
                }
            }
            else if (arg == "--shots")        opts.shots = parse_u64_cli(require_arg(i, argc, argv, "--shots"), "--shots");
            else if (arg == "--max-errors")   opts.target_errors = parse_u64_cli(require_arg(i, argc, argv, "--max-errors"), "--max-errors");
            else if (arg == "--warmup")       opts.warmup_shots = parse_u64_cli(require_arg(i, argc, argv, "--warmup"), "--warmup");
            else if (arg == "--p")            opts.error_rate_p = std::stod(require_arg(i, argc, argv, "--p"));
            else if (arg == "--seed") {
                opts.seed = parse_u64_cli(require_arg(i, argc, argv, "--seed"), "--seed", 0);
                seed_flag = true;
            }
            else throw std::invalid_argument("Unknown flag: " + arg);
        }

        if (seed_flag) {
            opts.decoder.relay.seed = opts.seed;
        }

        if (self_test)  return run_builtin_self_test(save_json) ? 0 : 1;
        if (mem_report) { print_memory_report(save_json); return 0; }
        if (!export_dir.empty()) { export_bb_codes(export_dir); return 0; }

        if (!dem_path.empty()) {
            const StimDEM dem = StimDEM::load_file(dem_path, opts.decoder.stage1.llr_clip);
            if (batch_b8 || !dets_b8_path.empty() || window_size > 0) {
                return run_batch_b8_mode(dem, opts, dets_b8_path, obs_b8_path, out_b8_path,
                                         gen_b8_prefix, window_size, commit_size, num_rounds,
                                         num_threads, json_out, save_json);
            }
            if (decode_stdin) {
                return decode_stdin_graph(dem.h, dem.prior_llrs, opts.decoder);
            }
            const BenchmarkReport report = run_dem_benchmark(dem, opts);
            if (json_out) print_benchmark_json(report, std::cout);
            else print_benchmark_report(report, std::cout);
            if (save_json) {
                std::ostringstream js;
                print_benchmark_json(report, js);
                const std::string stem = std::filesystem::path(dem_path).stem().string();
                save_json_file("dem_" + stem, js.str());
            }
            return 0;
        }

        if (ablate) {
            const std::size_t max_shots = (opts.shots > 0) ? opts.shots : 20000;
            const std::size_t target_errs = (opts.target_errors > 0) ? opts.target_errors : 100;
            const std::vector<double> ps = {0.001, 0.005, 0.01, 0.03};
            std::vector<CSSCode> codes;
            if (custom_code_flag) codes.push_back(load_builtin_code(code_name));
            else {
                codes.push_back(CSSCode::make_bb_72_12_6());
                codes.push_back(CSSCode::make_bb_144_12_12());
            }

            std::vector<BenchmarkReport> all_reports;
            for (const auto& c : codes) {
                for (double p : ps) {
                    const auto res = run_ablation(c, p, max_shots, target_errs, opts.seed, opts.decoder);
                    if (!json_out) print_ablation_table(res, std::cout);
                    all_reports.insert(all_reports.end(), res.begin(), res.end());
                }
            }
            if (json_out) print_ablation_json(all_reports, std::cout);
            if (save_json) {
                std::ostringstream js;
                print_ablation_json(all_reports, js);
                save_json_file(custom_code_flag ? ("ablate_" + code_name) : "ablate_bb72_bb144", js.str());
            }
            return 0;
        }

        CSSCode code;
        const bool any_file = !hx_path.empty() || !hz_path.empty() || !lx_path.empty() || !lz_path.empty();
        if (any_file) {
            if (hx_path.empty() || hz_path.empty() || lx_path.empty() || lz_path.empty()) {
                throw std::invalid_argument("Loading from files requires all four: --hx, --hz, --lx, --lz");
            }
            code = CSSCode::load_from_files("CustomCSS", hx_path, hz_path, lx_path, lz_path);
        } else {
            code = load_builtin_code(code_name);
        }

        if (decode_stdin) {
            return decode_stdin_batch(code, opts.decoder, opts.error_rate_p);
        }

        const BenchmarkReport report = run_benchmark(code, opts);
        if (json_out) print_benchmark_json(report, std::cout);
        else print_benchmark_report(report, std::cout);
        if (save_json) {
            std::ostringstream js;
            print_benchmark_json(report, js);
            save_json_file(code_name + "_bench", js.str());
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
