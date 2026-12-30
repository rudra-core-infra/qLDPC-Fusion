#include "qldpc/dem_loader.hpp"

#include "qldpc/decoder.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace qldpc {

namespace {

struct MechKey {
    std::vector<Index> dets;
    std::vector<Index> obs;

    bool operator==(const MechKey& other) const noexcept {
        return dets == other.dets && obs == other.obs;
    }
};

struct MechKeyHash {
    std::size_t operator()(const MechKey& k) const noexcept {
        std::size_t h = 0x9E3779B97F4A7C15ULL;
        auto mix = [&](std::size_t v) {
            v += 0x9E3779B97F4A7C15ULL;
            v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
            h ^= (v ^ (v >> 31)) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        };
        mix(k.dets.size());
        for (Index d : k.dets) mix(d);
        mix(k.obs.size() ^ 0xA5A5A5A5ULL);
        for (Index l : k.obs) mix(l);
        return h;
    }
};

// Toggle parity mod 2 in a sorted vector of indices.
void sort_and_cancel_mod2(std::vector<Index>& v) {
    if (v.size() <= 1) return;
    std::sort(v.begin(), v.end());
    std::size_t write = 0;
    for (std::size_t i = 0; i < v.size();) {
        std::size_t j = i + 1;
        while (j < v.size() && v[j] == v[i]) ++j;
        if (((j - i) & 1u) != 0u) {
            v[write++] = v[i];
        }
        i = j;
    }
    v.resize(write);
}

std::string_view trim_view(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv;
}

std::string_view strip_comment(std::string_view line) noexcept {
    const std::size_t hash_pos = line.find('#');
    if (hash_pos != std::string_view::npos) line = line.substr(0, hash_pos);
    return trim_view(line);
}

std::uint64_t parse_u64_strict(std::string_view tok, std::size_t line_no, const char* what) {
    if (tok.empty()) {
        throw std::runtime_error("DEM line " + std::to_string(line_no) + ": missing " + what);
    }
    std::uint64_t val = 0;
    for (char ch : tok) {
        if (ch < '0' || ch > '9') {
            throw std::runtime_error("DEM line " + std::to_string(line_no) + ": invalid integer '" +
                                     std::string(tok) + "' for " + what);
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (val > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
            throw std::overflow_error("DEM line " + std::to_string(line_no) + ": integer overflow for " + what);
        }
        val = val * 10ULL + digit;
    }
    return val;
}

double parse_prob_in_parens(std::string_view tok, std::size_t line_no) {
    const std::size_t lpar = tok.find('(');
    const std::size_t rpar = tok.find(')');
    if (lpar == std::string_view::npos || rpar == std::string_view::npos || rpar <= lpar + 1) {
        throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                 ": expected error(p), got '" + std::string(tok) + "'");
    }
    const std::string p_str(trim_view(tok.substr(lpar + 1, rpar - lpar - 1)));
    if (p_str.empty()) {
        throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                 ": invalid probability '" + p_str + "'");
    }
    errno = 0;
    char* endp = nullptr;
    const double p = std::strtod(p_str.c_str(), &endp);
    if (endp != p_str.c_str() + p_str.size()) {
        throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                 ": invalid probability '" + p_str + "'");
    }
    if (errno == ERANGE && p == 0.0) {
        return 0.0; // Subnormal underflow (e.g. 1e-400) -> exact 0 probability.
    }
    if (errno == ERANGE || !std::isfinite(p) || p < 0.0 || p > 1.0) {
        throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                 ": probability out of [0,1]: '" + p_str + "'");
    }
    return p;
}

struct DemLine {
    std::size_t      line_no = 0;
    std::string_view text;
};

struct ParseState {
    std::uint64_t det_offset      = 0;
    std::uint64_t max_det_plus1   = 0;
    std::uint64_t max_obs_plus1   = 0;
    std::unordered_map<MechKey, double, MechKeyHash> mech_probs;
    std::vector<MechKey> mech_order;

    void add_mechanism(MechKey key, double p) {
        for (Index d : key.dets) {
            if (static_cast<std::uint64_t>(d) + 1ULL > max_det_plus1) {
                max_det_plus1 = static_cast<std::uint64_t>(d) + 1ULL;
            }
        }
        for (Index l : key.obs) {
            if (static_cast<std::uint64_t>(l) + 1ULL > max_obs_plus1) {
                max_obs_plus1 = static_cast<std::uint64_t>(l) + 1ULL;
            }
        }
        if (p <= 0.0 || key.dets.empty()) {
            // Zero-probability or noiseless-syndrome mechanisms contribute no active check edges.
            if (p <= 0.0 || key.obs.empty()) return;
        }
        auto it = mech_probs.find(key);
        if (it == mech_probs.end()) {
            mech_order.push_back(key);
            mech_probs.emplace(std::move(key), p);
        } else {
            // Independent XOR probability combination (Stim canonical semantics).
            const double p1 = it->second;
            const double merged = p1 * (1.0 - p) + p * (1.0 - p1);
            if (merged <= 0.0) {
                mech_probs.erase(it);
            } else {
                it->second = merged;
            }
        }
    }
};

// Parse lines[start..end) recursively to support nested `repeat N { ... }` blocks.
void execute_dem_block(const std::vector<DemLine>& lines,
                       std::size_t start,
                       std::size_t end,
                       ParseState& st,
                       std::uint32_t depth = 0) {
    if (depth > 32) {
        throw std::runtime_error("DEM parser: repeat nesting depth exceeded 32");
    }

    for (std::size_t i = start; i < end; ++i) {
        std::string_view line = lines[i].text;
        const std::size_t line_no = lines[i].line_no;
        if (line.empty()) continue;

        // Extract first keyword token (delimited by whitespace or '(').
        std::size_t kw_end = 0;
        while (kw_end < line.size() &&
               !std::isspace(static_cast<unsigned char>(line[kw_end])) &&
               line[kw_end] != '(') {
            ++kw_end;
        }
        const std::string_view kw = line.substr(0, kw_end);

        if (kw == "repeat") {
            std::size_t pos = kw_end;
            while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
            std::size_t num_end = pos;
            while (num_end < line.size() && std::isdigit(static_cast<unsigned char>(line[num_end]))) ++num_end;
            const std::uint64_t reps = parse_u64_strict(line.substr(pos, num_end - pos), line_no, "repeat count");
            if (reps > 1000000ULL) {
                throw std::runtime_error("DEM line " + std::to_string(line_no) + ": repeat count too large");
            }
            const std::size_t brace_pos = line.find('{', num_end);
            if (brace_pos == std::string_view::npos) {
                throw std::runtime_error("DEM line " + std::to_string(line_no) + ": repeat missing '{'");
            }

            // Check if the matching '}' is on the same line (handles empty or single-line repeat blocks).
            std::size_t nesting = 1;
            std::size_t inline_close = std::string_view::npos;
            for (std::size_t c = brace_pos + 1; c < line.size(); ++c) {
                if (line[c] == '{') ++nesting;
                else if (line[c] == '}') {
                    --nesting;
                    if (nesting == 0) {
                        inline_close = c;
                        break;
                    }
                }
            }
            if (inline_close != std::string_view::npos) {
                const std::string_view inner = trim_view(line.substr(brace_pos + 1, inline_close - brace_pos - 1));
                if (!inner.empty() && reps > 0) {
                    const std::vector<DemLine> inline_lines = { DemLine{line_no, inner} };
                    for (std::uint64_t r = 0; r < reps; ++r) {
                        execute_dem_block(inline_lines, 0, inline_lines.size(), st, depth + 1);
                    }
                }
                const std::string_view trailing = trim_view(line.substr(inline_close + 1));
                if (!trailing.empty()) {
                    const std::vector<DemLine> trailing_lines = { DemLine{line_no, trailing} };
                    execute_dem_block(trailing_lines, 0, trailing_lines.size(), st, depth + 1);
                }
                continue;
            }

            // Multi-line repeat block: find matching closing '}' across subsequent lines.
            std::size_t close_idx = end;
            std::size_t close_col = std::string_view::npos;
            for (std::size_t j = i + 1; j < end; ++j) {
                const std::string_view ltxt = lines[j].text;
                for (std::size_t c = 0; c < ltxt.size(); ++c) {
                    const char ch = ltxt[c];
                    if (ch == '{') ++nesting;
                    else if (ch == '}') {
                        --nesting;
                        if (nesting == 0) {
                            close_idx = j;
                            close_col = c;
                            break;
                        }
                    }
                }
                if (close_idx != end) break;
            }
            if (close_idx == end) {
                throw std::runtime_error("DEM line " + std::to_string(line_no) + ": unclosed repeat block");
            }
            const std::string_view tail_after_open = trim_view(line.substr(brace_pos + 1));
            const std::string_view head_before_close = trim_view(lines[close_idx].text.substr(0, close_col));
            std::vector<DemLine> tail_line;
            if (!tail_after_open.empty()) tail_line.push_back(DemLine{line_no, tail_after_open});
            std::vector<DemLine> head_line;
            if (!head_before_close.empty()) head_line.push_back(DemLine{lines[close_idx].line_no, head_before_close});
            for (std::uint64_t r = 0; r < reps; ++r) {
                if (!tail_line.empty()) execute_dem_block(tail_line, 0, 1, st, depth + 1);
                execute_dem_block(lines, i + 1, close_idx, st, depth + 1);
                if (!head_line.empty()) execute_dem_block(head_line, 0, 1, st, depth + 1);
            }
            const std::string_view trailing = trim_view(lines[close_idx].text.substr(close_col + 1));
            if (!trailing.empty()) {
                const std::vector<DemLine> trailing_lines = { DemLine{lines[close_idx].line_no, trailing} };
                execute_dem_block(trailing_lines, 0, trailing_lines.size(), st, depth + 1);
            }
            i = close_idx;
            continue;
        }

        if (kw == "shift_detectors") {
            // Skip optional coordinate tuple (...) and parse trailing detector offset integer.
            std::size_t pos = kw_end;
            while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
            if (pos < line.size() && line[pos] == '(') {
                const std::size_t rpar = line.find(')', pos);
                if (rpar == std::string_view::npos) {
                    throw std::runtime_error("DEM line " + std::to_string(line_no) + ": unclosed '(' in shift_detectors");
                }
                pos = rpar + 1;
            }
            const std::string_view rest = trim_view(line.substr(pos));
            if (!rest.empty()) {
                const std::uint64_t delta = parse_u64_strict(rest, line_no, "shift_detectors offset");
                if (st.det_offset > std::numeric_limits<std::uint64_t>::max() - delta) {
                    throw std::overflow_error("DEM line " + std::to_string(line_no) + ": detector offset overflow");
                }
                st.det_offset += delta;
            }
            continue;
        }

        if (kw == "detector") {
            // Optional metadata: update max detector id if referenced.
            std::size_t pos = kw_end;
            if (pos < line.size() && line[pos] == '(') {
                const std::size_t rpar = line.find(')', pos);
                if (rpar != std::string_view::npos) pos = rpar + 1;
            }
            std::string_view rest = line.substr(pos);
            std::size_t p = 0;
            while (p < rest.size()) {
                while (p < rest.size() && std::isspace(static_cast<unsigned char>(rest[p]))) ++p;
                std::size_t t = p;
                while (t < rest.size() && !std::isspace(static_cast<unsigned char>(rest[t]))) ++t;
                const std::string_view tok = rest.substr(p, t - p);
                if (!tok.empty() && (tok[0] == 'D' || tok[0] == 'd')) {
                    const std::uint64_t raw_d = parse_u64_strict(tok.substr(1), line_no, "detector id");
                    if (st.det_offset > std::numeric_limits<std::uint64_t>::max() - raw_d) {
                        throw std::overflow_error("DEM line " + std::to_string(line_no) + ": detector id overflow");
                    }
                    const std::uint64_t d = st.det_offset + raw_d;
                    if (d >= static_cast<std::uint64_t>(kInvalidIndex)) {
                        throw std::overflow_error("DEM line " + std::to_string(line_no) + ": detector id exceeds Index");
                    }
                    if (d + 1ULL > st.max_det_plus1) st.max_det_plus1 = d + 1ULL;
                }
                p = t;
            }
            continue;
        }

        if (kw == "logical_observable") {
            std::string_view rest = line.substr(kw_end);
            std::size_t p = 0;
            while (p < rest.size()) {
                while (p < rest.size() && std::isspace(static_cast<unsigned char>(rest[p]))) ++p;
                std::size_t t = p;
                while (t < rest.size() && !std::isspace(static_cast<unsigned char>(rest[t]))) ++t;
                const std::string_view tok = rest.substr(p, t - p);
                if (!tok.empty() && (tok[0] == 'L' || tok[0] == 'l')) {
                    const std::uint64_t l = parse_u64_strict(tok.substr(1), line_no, "observable id");
                    if (l >= static_cast<std::uint64_t>(kInvalidIndex)) {
                        throw std::overflow_error("DEM line " + std::to_string(line_no) + ": observable id exceeds Index");
                    }
                    if (l + 1ULL > st.max_obs_plus1) st.max_obs_plus1 = l + 1ULL;
                }
                p = t;
            }
            continue;
        }

        if (kw == "tag" || kw == "}" || kw == "error_model") {
            continue;
        }

        if (kw == "error") {
            // Find closing ')' of error(p).
            const std::size_t rpar = line.find(')', kw_end);
            if (rpar == std::string_view::npos) {
                throw std::runtime_error("DEM line " + std::to_string(line_no) + ": unclosed '(' in error(p)");
            }
            const double p = parse_prob_in_parens(line.substr(kw_end, rpar - kw_end + 1), line_no);

            MechKey key;
            std::string_view rest = line.substr(rpar + 1);
            std::size_t pos = 0;
            while (pos < rest.size()) {
                while (pos < rest.size() && std::isspace(static_cast<unsigned char>(rest[pos]))) ++pos;
                if (pos >= rest.size()) break;
                if (rest[pos] == '^') {
                    ++pos; // Hyperedge separator (graphlike decomposition hint)
                    continue;
                }
                std::size_t tok_end = pos;
                while (tok_end < rest.size() &&
                       !std::isspace(static_cast<unsigned char>(rest[tok_end])) &&
                       rest[tok_end] != '^') {
                    ++tok_end;
                }
                const std::string_view tok = rest.substr(pos, tok_end - pos);
                pos = tok_end;
                if (tok.empty()) continue;

                const char prefix = tok[0];
                if (prefix == 'D' || prefix == 'd') {
                    const std::uint64_t id = st.det_offset + parse_u64_strict(tok.substr(1), line_no, "detector id");
                    if (id >= static_cast<std::uint64_t>(kInvalidIndex)) {
                        throw std::overflow_error("DEM line " + std::to_string(line_no) + ": detector id exceeds Index");
                    }
                    key.dets.push_back(static_cast<Index>(id));
                } else if (prefix == 'L' || prefix == 'l') {
                    const std::uint64_t id = parse_u64_strict(tok.substr(1), line_no, "observable id");
                    if (id >= static_cast<std::uint64_t>(kInvalidIndex)) {
                        throw std::overflow_error("DEM line " + std::to_string(line_no) + ": observable id exceeds Index");
                    }
                    key.obs.push_back(static_cast<Index>(id));
                } else {
                    throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                             ": unexpected target token '" + std::string(tok) + "'");
                }
            }

            sort_and_cancel_mod2(key.dets);
            sort_and_cancel_mod2(key.obs);
            st.add_mechanism(std::move(key), p);
            continue;
        }

        throw std::runtime_error("DEM line " + std::to_string(line_no) +
                                 ": unsupported directive '" + std::string(kw) + "'");
    }
}

} // namespace

StimDEM StimDEM::parse_text(std::string_view text, std::string_view name, Scalar llr_clip) {
    std::vector<DemLine> lines;
    std::size_t pos = 0;
    std::size_t line_no = 0;
    while (pos < text.size()) {
        std::size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) end = text.size();
        ++line_no;
        const std::string_view clean = strip_comment(text.substr(pos, end - pos));
        if (!clean.empty()) {
            lines.push_back(DemLine{line_no, clean});
        }
        pos = (end < text.size()) ? end + 1 : end;
    }

    ParseState st;
    execute_dem_block(lines, 0, lines.size(), st);

    std::vector<std::pair<MechKey, double>> active_mechs;
    active_mechs.reserve(st.mech_probs.size());
    for (MechKey& k : st.mech_order) {
        auto node = st.mech_probs.extract(k);
        if (!node.empty() && node.mapped() > 0.0) {
            active_mechs.emplace_back(std::move(node.key()), node.mapped());
        }
    }

    if (active_mechs.empty() || st.max_det_plus1 == 0) {
        throw std::runtime_error("DEM '" + std::string(name) + "': no active error mechanisms or detectors found");
    }

    StimDEM dem;
    dem.name            = std::string(name);
    dem.num_detectors   = static_cast<std::size_t>(st.max_det_plus1);
    dem.num_observables = static_cast<std::size_t>(st.max_obs_plus1);
    dem.num_mechanisms  = active_mechs.size();

    if (dem.num_mechanisms >= static_cast<std::size_t>(kInvalidIndex)) {
        throw std::overflow_error("StimDEM: mechanism count exceeds 32-bit Index range");
    }

    std::vector<std::pair<Index, Index>> edges;
    dem.error_probs.resize(dem.num_mechanisms);
    dem.prior_llrs.resize(dem.num_mechanisms);
    dem.l.rows = dem.num_observables;
    dem.l.cols = dem.num_mechanisms;
    if (dem.num_observables > 0 && dem.num_mechanisms > std::numeric_limits<std::size_t>::max() / dem.num_observables) {
        throw std::overflow_error("StimDEM: observable matrix size overflow");
    }
    dem.l.data.assign(dem.num_observables * dem.num_mechanisms, 0);

    for (std::size_t j = 0; j < dem.num_mechanisms; ++j) {
        const MechKey& k = active_mechs[j].first;
        const double p = active_mechs[j].second;
        dem.error_probs[j] = p;
        dem.prior_llrs[j]  = RelayBPDecoder::prob_to_llr(p, llr_clip);

        for (Index d : k.dets) {
            edges.emplace_back(d, static_cast<Index>(j));
        }
        for (Index obs_id : k.obs) {
            dem.l.at(obs_id, j) ^= 1u;
        }
    }

    dem.h = TannerGraph::from_edges(dem.num_detectors, dem.num_mechanisms, edges);
    if (!dem.h.validate()) {
        throw std::logic_error("StimDEM: generated TannerGraph H failed validation");
    }
    return dem;
}

StimDEM StimDEM::load_file(const std::string& filepath, Scalar llr_clip) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open Stim DEM file: " + filepath);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_text(oss.str(), filepath, llr_clip);
}

} // namespace qldpc
