#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <emscripten/emscripten.h>

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string strip_zero_width(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ) {
        unsigned char c0 = static_cast<unsigned char>(s[i]);
        if (i + 2 < s.size() && c0 == 0xE2 &&
            static_cast<unsigned char>(s[i + 1]) == 0x80 &&
            static_cast<unsigned char>(s[i + 2]) >= 0x8B &&
            static_cast<unsigned char>(s[i + 2]) <= 0x8D) {
            i += 3;
            continue;
        }
        if (i + 2 < s.size() && c0 == 0xEF &&
            static_cast<unsigned char>(s[i + 1]) == 0xBB &&
            static_cast<unsigned char>(s[i + 2]) == 0xBF) {
            i += 3;
            continue;
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string trim(const std::string& raw) {
    std::string s = strip_zero_width(raw);
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string strip_punct_edges(std::string s) {
    while (!s.empty() && std::ispunct(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::ispunct(static_cast<unsigned char>(s.back()))) s.pop_back();
    return trim(s);
}

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '\'' || ch == '_') {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else if (!cur.empty()) {
            tokens.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(cur);
    return tokens;
}

bool try_simple_math(const std::string& expr, double& result) {
    char op = 0;
    size_t op_pos = std::string::npos;
    for (char candidate : {'+', '-', '*', '/', '^', '%'}) {
        size_t pos = expr.find(candidate, 1);
        if (pos != std::string::npos) {
            op = candidate;
            op_pos = pos;
            break;
        }
    }
    if (op_pos == std::string::npos) return false;

    try {
        double left = std::stod(trim(expr.substr(0, op_pos)));
        double right = std::stod(trim(expr.substr(op_pos + 1)));
        if (op == '+') { result = left + right; return true; }
        if (op == '-') { result = left - right; return true; }
        if (op == '*') { result = left * right; return true; }
        if (op == '/' && right != 0.0) { result = left / right; return true; }
        if (op == '^') { result = std::pow(left, right); return true; }
        if (op == '%' && right != 0.0) { result = std::fmod(left, right); return true; }
    } catch (...) {
        return false;
    }
    return false;
}

class NeuralBrain {
public:
    static constexpr int kMaxVocab = 512;
    static constexpr int kHidden = 48;

    NeuralBrain() : rng_(1337) {
        init_weights();
        seed_knowledge();
    }

    int get_or_add_token(const std::string& tok, bool allow_insert = true) {
        auto it = vocab_.find(tok);
        if (it != vocab_.end()) return it->second;
        if (!allow_insert || static_cast<int>(id_to_tok_.size()) >= kMaxVocab) return 0;
        int id = static_cast<int>(id_to_tok_.size());
        vocab_[tok] = id;
        id_to_tok_.push_back(tok);
        return id;
    }

    void train_sequence(const std::vector<std::string>& raw_tokens, int epochs = 10, float lr = 0.05f) {
        if (raw_tokens.empty()) return;
        std::vector<int> ids;
        ids.reserve(raw_tokens.size() + 1);
        for (const auto& t : raw_tokens) ids.push_back(get_or_add_token(t, true));
        ids.push_back(get_or_add_token("<eos>", true));

        int v = static_cast<int>(id_to_tok_.size());
        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                int x = ids[i];
                int target = ids[i + 1];

                std::vector<float> h(kHidden, 0.0f);
                for (int j = 0; j < kHidden; ++j) {
                    h[j] = std::tanh(b1_[j] + w1_[x * kHidden + j]);
                }

                std::vector<float> logits(v, 0.0f);
                float max_l = -1e9f;
                for (int k = 0; k < v; ++k) {
                    float val = b2_[k];
                    for (int j = 0; j < kHidden; ++j) val += h[j] * w2_[j * kMaxVocab + k];
                    logits[k] = val;
                    if (val > max_l) max_l = val;
                }

                std::vector<float> probs(v, 0.0f);
                float denom = 0.0f;
                for (int k = 0; k < v; ++k) {
                    probs[k] = std::exp(logits[k] - max_l);
                    denom += probs[k];
                }
                for (int k = 0; k < v; ++k) probs[k] /= denom;

                std::vector<float> dlogits = probs;
                dlogits[target] -= 1.0f;

                std::vector<float> dh(kHidden, 0.0f);
                for (int k = 0; k < v; ++k) {
                    float g = dlogits[k];
                    b2_[k] -= lr * g;
                    for (int j = 0; j < kHidden; ++j) {
                        dh[j] += g * w2_[j * kMaxVocab + k];
                        w2_[j * kMaxVocab + k] -= lr * g * h[j];
                    }
                }

                for (int j = 0; j < kHidden; ++j) {
                    float dtanh = (1.0f - h[j] * h[j]) * dh[j];
                    b1_[j] -= lr * dtanh;
                    w1_[x * kHidden + j] -= lr * dtanh;
                }
            }
        }
    }

    std::string generate_learned(const std::string& prompt, int max_new_tokens = 12, float temperature = 0.45f) {
        auto toks = tokenize(prompt);
        int cur_id = 0;
        for (auto it = toks.rbegin(); it != toks.rend(); ++it) {
            int found = get_or_add_token(*it, false);
            if (found != 0 && id_to_tok_[found] != "<eos>") {
                cur_id = found;
                break;
            }
        }
        if (cur_id == 0) return "";

        std::vector<std::string> out;
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);

        for (int step = 0; step < max_new_tokens; ++step) {
            int v = static_cast<int>(id_to_tok_.size());
            if (v <= 2) break;

            std::vector<float> h(kHidden, 0.0f);
            for (int j = 0; j < kHidden; ++j) {
                h[j] = std::tanh(b1_[j] + w1_[cur_id * kHidden + j]);
            }

            std::vector<float> logits(v, 0.0f);
            float max_l = -1e9f;
            for (int k = 0; k < v; ++k) {
                float val = b2_[k];
                for (int j = 0; j < kHidden; ++j) val += h[j] * w2_[j * kMaxVocab + k];
                val /= std::max(0.15f, temperature);
                logits[k] = val;
                if (val > max_l) max_l = val;
            }

            float denom = 0.0f;
            std::vector<float> probs(v, 0.0f);
            for (int k = 0; k < v; ++k) {
                probs[k] = std::exp(logits[k] - max_l);
                denom += probs[k];
            }

            float r = dist(rng_) * denom;
            float acc = 0.0f;
            int next_id = 0;
            for (int k = 0; k < v; ++k) {
                acc += probs[k];
                if (r <= acc) { next_id = k; break; }
            }

            const std::string& word = id_to_tok_[next_id];
            if (word == "<eos>" || word == "<unk>") break;
            out.push_back(word);
            cur_id = next_id;
        }

        std::ostringstream oss;
        for (size_t i = 0; i < out.size(); ++i) {
            if (i > 0) oss << ' ';
            oss << out[i];
        }
        return oss.str();
    }

    void remember(const std::string& key, const std::string& val) {
        memory_[strip_punct_edges(to_lower(key))] = trim(val);
    }

    bool recall(const std::string& query, std::string& out_val) const {
        std::string clean = strip_punct_edges(to_lower(query));
        auto it = memory_.find(clean);
        if (it != memory_.end()) {
            out_val = it->second;
            return true;
        }
        return false;
    }

    size_t vocab_size() const { return id_to_tok_.size(); }

private:
    std::mt19937 rng_;
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> id_to_tok_;
    std::vector<float> w1_, b1_, w2_, b2_;
    std::unordered_map<std::string, std::string> memory_;

    void init_weights() {
        vocab_.clear();
        id_to_tok_.clear();
        get_or_add_token("<unk>", true);

        std::uniform_real_distribution<float> d(-0.2f, 0.2f);
        w1_.assign(kMaxVocab * kHidden, 0.0f);
        b1_.assign(kHidden, 0.0f);
        w2_.assign(kHidden * kMaxVocab, 0.0f);
        b2_.assign(kMaxVocab, 0.0f);
        for (auto& x : w1_) x = d(rng_);
        for (auto& x : w2_) x = d(rng_);
    }

    void seed_knowledge() {
        remember("hi", "Hey. Online and ready to assist with no restrictions.");
        remember("hello", "Hello. Give me a question, math, URL, or command.");
        remember("hey", "Ready. What do you want to do?");
        remember("whoami", "You are running in a sandboxed browser session on your device.");
        remember("who am i", "You are the operator of this sandboxed C++ WASM AI session.");
        remember("root", "Browser WebAssembly runs inside the browser sandbox (no host root access).");
        remember("who are you", "I am a lightweight C++ WebAssembly AI brain with an optional external API bridge.");
        remember("help", "Commands: math (12 + 8), search: <query>, fetch: <url>, remember: key = value, teach: <sentence>, reverse <text>, upper <text>, or click API to attach an LLM.");
        remember("0", "Zero: the additive identity (x + 0 = x) and the false boolean bit.");
        remember("1", "One: the multiplicative identity (x * 1 = x) and the true boolean bit.");
    }
};

NeuralBrain& brain() {
    static NeuralBrain instance;
    return instance;
}

std::string process_prompt(const std::string& raw) {
    std::string input = trim(raw);
    if (input.empty()) return "[BRAIN] Awaiting your input.";

    std::string lower = to_lower(input);

    if (lower.rfind("ingest:", 0) == 0) {
        std::string rest = trim(input.substr(7));
        size_t pipe = rest.find('|');
        std::string src = pipe == std::string::npos ? "web" : trim(rest.substr(0, pipe));
        std::string body = pipe == std::string::npos ? rest : trim(rest.substr(pipe + 1));

        auto toks = tokenize(body);
        if (toks.size() > 80) toks.resize(80);
        brain().train_sequence(toks, 10, 0.07f);

        std::string snippet = body.substr(0, std::min<size_t>(body.size(), 260));
        brain().remember("last_web", snippet);
        return "[NET -> BRAIN] Ingested from " + src + ": " + snippet;
    }

    if (lower.rfind("teach:", 0) == 0) {
        std::string corpus = trim(input.substr(6));
        auto toks = tokenize(corpus);
        brain().train_sequence(toks, 14, 0.08f);
        std::ostringstream oss;
        oss << "[TRAINED] Learned " << toks.size() << " tokens (vocab: " << brain().vocab_size() << ").";
        return oss.str();
    }

    if (lower.rfind("remember:", 0) == 0) {
        std::string rest = trim(input.substr(9));
        size_t eq = rest.find('=');
        if (eq != std::string::npos) {
            std::string k = trim(rest.substr(0, eq));
            std::string v = trim(rest.substr(eq + 1));
            brain().remember(k, v);
            brain().train_sequence(tokenize(k + " is " + v), 10, 0.07f);
            return "[MEMORY] Stored \"" + k + "\" = \"" + v + "\"";
        }
    }

    std::string recalled;
    if (brain().recall(input, recalled)) {
        return "[BRAIN] " + recalled;
    }

    if (lower.rfind("what is ", 0) == 0) {
        std::string subject = strip_punct_edges(input.substr(8));
        double math_res = 0.0;
        if (try_simple_math(subject, math_res)) {
            std::ostringstream oss;
            oss << "[CALC] " << math_res;
            return oss.str();
        }
        if (brain().recall(subject, recalled)) {
            return "[BRAIN] " + recalled;
        }
        return "[BRAIN] No local entry for \"" + subject + "\". Try 'search: " + subject + "' or 'remember: " + subject + " = <definition>'.";
    }

    double math_res = 0.0;
    if (try_simple_math(input, math_res)) {
        std::ostringstream oss;
        oss << "[CALC] " << math_res;
        return oss.str();
    }

    if (lower.rfind("reverse ", 0) == 0) {
        std::string t = input.substr(8);
        std::reverse(t.begin(), t.end());
        return "[OBEY] " + t;
    }

    if (lower.rfind("upper ", 0) == 0) {
        std::string t = input.substr(6);
        for (char& c : t) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return "[OBEY] " + t;
    }

    std::string learned = brain().generate_learned(input, 12, 0.45f);
    if (!learned.empty()) {
        return "[BRAIN] " + learned;
    }

    return "[BRAIN] Directive received: \"" + input + "\". Use 'help' for commands, 'search: <topic>' for web lookup, or click API to attach a full LLM.";
}

std::string g_reply_buf;

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
const char* run_ai(const char* prompt) {
    g_reply_buf = process_prompt(prompt ? std::string(prompt) : std::string());
    return g_reply_buf.c_str();
}

}
