#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Vec = std::vector<float>;
enum class Precision { fp32, fp16, int8 };

uint16_t half_bits(float x) {
    unsigned sign = std::signbit(x) ? 0x8000 : 0;
    float a = std::abs(x);
    if (a < std::ldexp(1.f, -14))
        return static_cast<uint16_t>(sign | unsigned(std::nearbyint(std::ldexp(a, 24))));
    int exponent;
    float fraction = std::frexp(a, &exponent);
    auto significand = unsigned(std::nearbyint(std::ldexp(fraction, 11)));
    return static_cast<uint16_t>(sign | ((unsigned(exponent + 13) << 10) + significand));
}

float from_half(uint16_t h) {
    int exponent = (h >> 10) & 31;
    int mantissa = h & 1023;
    float value = exponent ? std::ldexp(float(1024 + mantissa), exponent - 25)
                           : std::ldexp(float(mantissa), -24);
    return (h & 0x8000) ? -value : value;
}

struct Matrix {
    int rows, cols;
    Vec full, scales;
    std::vector<uint16_t> halves;
    std::vector<int8_t> integers;

    Matrix(std::istream& in, int r, int c, Precision precision) : rows(r), cols(c) {
        Vec row(cols);
        for (int i = 0; i < rows; ++i) {
            float peak = 0;
            for (auto& weight : row) {
                if (!(in >> weight) || !std::isfinite(weight) || std::abs(weight) > 65504)
                    throw std::runtime_error("Invalid checkpoint weight");
                peak = std::max(peak, std::abs(weight));
            }
            if (precision == Precision::fp32) full.insert(full.end(), row.begin(), row.end());
            else if (precision == Precision::fp16) {
                for (float weight : row) halves.push_back(half_bits(weight));
            } else {
                float scale = peak == 0 ? 1 : peak / 127;
                scales.push_back(scale);
                for (float weight : row) integers.push_back(static_cast<int8_t>(std::nearbyint(weight / scale)));
            }
        }
    }

    float weight(int r, int c) const {
        int i = r * cols + c;
        if (!full.empty()) return full[i];
        if (!halves.empty()) return from_half(halves[i]);
        return scales[r] * integers[i];
    }

    Vec operator()(const Vec& x) const {
        Vec result(rows);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) result[r] += weight(r, c) * x[c];
        return result;
    }

    size_t bytes() const { return 4 * (full.size() + scales.size()) + 2 * halves.size() + integers.size(); }
};

struct Model {
    int vocab, context, width;
    std::string alphabet;
    std::vector<Matrix> weights;
    explicit Model(const std::string& file, Precision precision) {
        std::ifstream in(file);
        std::string tag;
        if (!(in >> tag >> vocab >> context >> width) || tag != "WEATHER1" ||
            vocab < 2 || vocab > 95 || context < 1 || context > 1024 || width < 1 || width > 512)
            throw std::runtime_error("Cannot read model header: " + file);
        for (int i = 0; i < vocab; ++i) {
            int ch;
            if (!(in >> ch) || ch < 32 || ch > 126 || alphabet.find(char(ch)) != std::string::npos)
                throw std::runtime_error("Invalid tokenizer alphabet");
            alphabet += char(ch);
        }
        weights.emplace_back(in, vocab, width, precision);
        weights.emplace_back(in, context, width, precision);
        for (int i = 0; i < 4; ++i) weights.emplace_back(in, width, width, precision);
        weights.emplace_back(in, width * 2, width, precision);
        weights.emplace_back(in, width, width * 2, precision);
        weights.emplace_back(in, vocab, width, precision);
        if (in >> tag) throw std::runtime_error("Unexpected trailing checkpoint data");
    }
};

struct Decoder {
    const Model& m;
    std::vector<Vec> keys, values;

    Vec step(size_t token) {
        const auto& w = m.weights;
        Vec x(m.width);
        for (int i = 0; i < m.width; ++i)
            x[i] = w[0].weight(static_cast<int>(token), i) + w[1].weight(static_cast<int>(keys.size()), i);
        Vec query = w[2](x);
        keys.push_back(w[3](x));
        values.push_back(w[4](x));
        Vec scores(keys.size());
        for (size_t j = 0; j < keys.size(); ++j) {
            for (int i = 0; i < m.width; ++i) scores[j] += query[i] * keys[j][i];
            scores[j] /= std::sqrt(float(m.width));
        }
        float peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
        for (float& score : scores) { score = std::exp(score - peak); sum += score; }
        Vec mixture(m.width);
        for (size_t j = 0; j < keys.size(); ++j)
            for (int i = 0; i < m.width; ++i) mixture[i] += (scores[j] / sum) * values[j][i];
        Vec projected = w[5](mixture);
        for (int i = 0; i < m.width; ++i) x[i] += projected[i];
        Vec hidden = w[6](x);
        for (auto& value : hidden) value = std::max(0.f, value);
        Vec down = w[7](hidden);
        for (int i = 0; i < m.width; ++i) x[i] += down[i];
        return w[8](x);
    }
};

int number(const std::string& value, int low, int high) {
    size_t end = 0;
    int n = std::stoi(value, &end);
    if (end != value.size() || n < low || n > high) throw std::runtime_error("Invalid number: " + value);
    return n;
}

struct Options {
    std::string file = "model/weather.model";
    Precision precision = Precision::fp32;
    int count = 32, threads = 1;
    bool logits = false;
    std::vector<std::string> prompts;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--logits") { o.logits = true; continue; }
        if (++i == argc) throw std::runtime_error("Missing value for " + arg);
        std::string value = argv[i];
        if (arg == "--model") o.file = value;
        else if (arg == "--prompt") o.prompts.push_back(value);
        else if (arg == "--tokens") o.count = number(value, 0, 1024);
        else if (arg == "--threads") o.threads = number(value, 1, 64);
        else if (arg == "--precision") {
            if (value == "fp16") o.precision = Precision::fp16;
            else if (value == "int8") o.precision = Precision::int8;
            else if (value != "fp32") throw std::runtime_error("Use fp32, fp16 or int8");
            else o.precision = Precision::fp32;
        } else throw std::runtime_error("Unknown option: " + arg);
    }
    if (o.prompts.empty()) o.prompts.push_back("the ");
    return o;
}

std::string complete(const Model& m, std::string text, int count) {
    Decoder decoder{m, {}, {}};
    Vec logits;
    for (char ch : text) logits = decoder.step(m.alphabet.find(ch));
    for (int n = 0; n < count; ++n) {
        auto token = static_cast<size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        text += m.alphabet[token];
        if (n + 1 < count) logits = decoder.step(token);
    }
    return text;
}

int main(int argc, char** argv) try {
    Options o = parse(argc, argv);
    Model model(o.file, o.precision);
    for (const auto& prompt : o.prompts) {
        if (prompt.empty() || prompt.find_first_not_of(model.alphabet) != std::string::npos)
            throw std::runtime_error("Use a nonempty prompt from alphabet [" + model.alphabet + "]");
        if (prompt.size() + (o.logits ? 0 : o.count) > size_t(model.context))
            throw std::runtime_error("Prompt and output exceed the model context of " + std::to_string(model.context));
    }
    size_t bytes = 0;
    for (const auto& weight : model.weights) bytes += weight.bytes();
    std::cerr << "Weight storage: " << bytes << " bytes\n";
    if (o.logits) {
        for (const auto& prompt : o.prompts) {
            Decoder decoder{model, {}, {}};
            Vec scores;
            for (char ch : prompt) scores = decoder.step(model.alphabet.find(ch));
            for (float score : scores) std::cout << std::setprecision(9) << score << ' ';
            std::cout << '\n';
        }
        return 0;
    }
    std::atomic<size_t> next{0};
    std::vector<std::string> output(o.prompts.size());
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1)) < output.size();)
            output[i] = complete(model, o.prompts[i], o.count);
    };
    std::vector<std::thread> workers;
    for (size_t i = 1; i < std::min(size_t(o.threads), output.size()); ++i) workers.emplace_back(work);
    work();
    for (auto& t : workers) t.join();
    for (const auto& line : output) std::cout << line << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "weather: " << error.what() << '\n';
    return 1;
}
