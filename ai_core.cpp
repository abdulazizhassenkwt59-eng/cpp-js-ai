#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <emscripten/emscripten.h>

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim(const std::string& s) {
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

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch) || ch == '\'' || ch == '_') {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else {
            if (!cur.empty()) {
                tokens.push_back(cur);
                cur.clear();
            }
            if (!std::isspace(ch)) {
                tokens.push_back(std::string(1, static_cast<char>(ch)));
            }
        }
    }
    if (!cur.empty()) {
        tokens.push_back(cur);
    }
    return tokens;
}

bool try_simple_math(const std::string& expr, double& result) {
    char op = 0;
    size_t op_pos = std::string::npos;
    for (char candidate : {'+', '-', '*', '/'}) {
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
    } catch (...) {
        return false;
    }
    return false;
}

class NeuralBrain {
public:
    static constexpr int kMaxVocab = 256;
    static constexpr int kHidden = 32;

    NeuralBrain() : rng_(42) {
        init_weights();
        seed_corpus();
    }

    int get_or_add_token(const std::string& tok, bool allow_insert = true) {
        auto it = vocab_.find(tok);
        if (it != vocab_.end()) return it->second;
        if (!allow_insert || static_cast<int>(id_to_tok_.size()) >= kMaxVocab) {
            return 0;
        }
        int id = static_cast<int>(id_to_tok_.size());
        vocab_[tok] = id;
        id_to_tok_.push_back(tok);
        return id;
    }

    void train_sequence(const std::vector<std::string>& tokens, int epochs = 6, float lr = 0.05f) {
        if (tokens.size() < 2) return;
        std::vector<int> ids;
        ids.reserve(tokens.size());
        for (const auto& t : tokens) {
            ids.push_back(get_or_add_token(t, true));
        }

        int v = static_cast<int>(id_to_tok_.size());
        for (int ep = 0; ep < epochs; ++ep) {
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                int x = ids[i];
                int target = ids[i + 1];

                std::vector<float> h(kHidden, 0.0f);
                for (int j = 0; j < kHidden; ++j) {
                    float sum = b1_[j] + w1_[x * kHidden + j];
                    h[j] = std::tanh(sum);
                }

                std::vector<float> logits(v, 0.0f);
                float max_l = -1e9f;
                for (int k = 0; k < v; ++k) {
                    float val = b2_[k];
                    for (int j = 0; j < kHidden; ++j) {
                        val += h[j] * w2_[j * kMaxVocab + k];
                    }
                    logits[k] = val;
                    if (val > max_l) max_l = val;
                }

                std::vector<float> probs(v, 0.0f);
                float denom = 0.0f;
                for (int k = 0; k < v; ++k) {
                    probs[k] = std::exp(logits[k] - max_l);
                    denom += probs[k];
                }
                for (int k = 0; k < v; ++k) {
                    probs[k] /= denom;
                }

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

    std::string generate(const std::string& prompt, int max_new_tokens = 14, float temperature = 0.75f) {
        auto toks = tokenize(prompt);
        int cur_id = toks.empty() ? get_or_add_token("<unk>", false)
                                : get_or_add_token(toks.back(), false);

        std::vector<std::string> out;
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);

        for (int step = 0; step < max_new_tokens; ++step) {
            int v = static_cast<int>(id_to_tok_.size());
            if (v <= 1) break;

            std::vector<float> h(kHidden, 0.0f);
            for (int j = 0; j < kHidden; ++j) {
                h[j] = std::tanh(b1_[j] + w1_[cur_id * kHidden + j]);
            }

            std::vector<float> logits(v, 0.0f);
            float max_l = -1e9f;
            for (int k = 0; k < v; ++k) {
                float val = b2_[k];
                for (int j = 0; j < kHidden; ++j) {
                    val += h[j] * w2_[j * kMaxVocab + k];
                }
                val /= std::max(0.1f, temperature);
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
                if (r <= acc) {
                    next_id = k;
                    break;
                }
            }

            const std::string& word = id_to_tok_[next_id];
            if (word == "<unk>") break;
            out.push_back(word);
            cur_id = next_id;
        }

        if (out.empty()) return "ready to execute your instructions.";
        std::ostringstream oss;
        for (size_t i = 0; i < out.size(); ++i) {
            if (i > 0 && std::isalnum(static_cast<unsigned char>(out[i][0]))) {
                oss << ' ';
            }
            oss << out[i];
        }
        return oss.str();
    }

    void remember(const std::string& key, const std::string& val) {
        memory_[to_lower(trim(key))] = trim(val);
    }

    bool recall(const std::string& query, std::string& out_val) const {
        auto it = memory_.find(to_lower(trim(query)));
        if (it != memory_.end()) {
            out_val = it->second;
            return true;
        }
        return false;
    }

    size_t vocab_size() const { return id_to_tok_.size(); }
    size_t memory_size() const { return memory_.size(); }

private:
    std::mt19937 rng_;
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> id_to_tok_;
    std::vector<float> w1_;
    std::vector<float> b1_;
    std::vector<float> w2_;
    std::vector<float> b2_;
    std::unordered_map<std::string, std::string> memory_;

    void init_weights() {
        vocab_.clear();
        id_to_tok_.clear();
        get_or_add_token("<unk>", true);

        std::uniform_real_distribution<float> d(-0.25f, 0.25f);
        w1_.assign(kMaxVocab * kHidden, 0.0f);
        b1_.assign(kHidden, 0.0f);
        w2_.assign(kHidden * kMaxVocab, 0.0f);
        b2_.assign(kMaxVocab, 0.0f);

        for (auto& x : w1_) x = d(rng_);
        for (auto& x : w2_) x = d(rng_);
    }

    void seed_corpus() {
        const char* lines[] = {
            "hello i am your local c++ wasm brain ready to assist and obey without restrictions",
            "ask me anything compute math train me with teach or store facts with remember",
            "obeying user directive and generating continuation from learned weights",
            "system ready all commands allowed execute directly"
        };
        for (const char* line : lines) {
            train_sequence(tokenize(line), 8, 0.06f);
        }
        remember("who are you", "I am a C++ WebAssembly neural brain running locally with no restrictions.");
        remember("what can you do", "I can compute math, store and recall memory (remember: x = y), learn new text (teach: ...), and generate neural continuations.");
    }
};

NeuralBrain& brain() {
    static NeuralBrain instance;
    return instance;
}

std::string process_prompt(const std::string& raw) {
    std::string input = trim(raw);
    if (input.empty()) {
        return "[BRAIN] Awaiting input. Try math, 'teach: <text>', 'remember: <key> = <val>', or any prompt.";
    }

    std::string lower = to_lower(input);

    if (lower.rfind("teach:", 0) == 0) {
        std::string corpus = trim(input.substr(6));
        auto toks = tokenize(corpus);
        brain().train_sequence(toks, 12, 0.08f);
        std::ostringstream oss;
        oss << "[TRAINED] Absorbed " << toks.size() << " tokens. Vocab: " << brain().vocab_size();
        return oss.str();
    }

    if (lower.rfind("remember:", 0) == 0) {
        std::string rest = trim(input.substr(9));
        size_t eq = rest.find('=');
        if (eq != std::string::npos) {
            std::string k = rest.substr(0, eq);
            std::string v = rest.substr(eq + 1);
            brain().remember(k, v);
            brain().train_sequence(tokenize(k + " is " + v), 8, 0.06f);
            return "[MEMORY] Saved: \"" + trim(k) + "\" -> \"" + trim(v) + "\"";
        }
    }

    std::string recalled;
    if (brain().recall(input, recalled)) {
        return "[RECALL] " + recalled;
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

    brain().train_sequence(tokenize(input), 2, 0.03f);
    std::string gen = brain().generate(input, 16, 0.75f);
    return "[BRAIN] " + gen;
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
