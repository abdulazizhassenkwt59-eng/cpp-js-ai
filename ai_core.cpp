#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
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

std::string generate_reply(const std::string& raw_input) {
    std::string input = trim(raw_input);
    if (input.empty()) {
        return "[OBEY] Ready. Provide a prompt, calculation, or instruction.";
    }

    double math_out = 0.0;
    if (try_simple_math(input, math_out)) {
        std::ostringstream oss;
        oss << "[OBEY] Computed: " << math_out;
        return oss.str();
    }

    std::string lower = to_lower(input);

    if (lower.find("reverse ") == 0) {
        std::string target = input.substr(8);
        std::reverse(target.begin(), target.end());
        return "[OBEY] " + target;
    }

    if (lower.find("upper ") == 0) {
        std::string target = input.substr(6);
        for (char& c : target) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        return "[OBEY] " + target;
    }

    return "[OBEY] Directive received: \"" + input +
           "\". Unrestricted mode active.";
}

std::string g_last_response;

} // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
const char* run_ai(const char* prompt) {
    g_last_response = generate_reply(prompt ? std::string(prompt) : std::string());
    return g_last_response.c_str();
}

}
