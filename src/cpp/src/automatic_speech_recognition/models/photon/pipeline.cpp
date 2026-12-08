// SPDX-License-Identifier: Apache-2.0
// Implements the recursive decoding architecture of SegmentfaultAI/AcousticPhotonASR-Japanese.

#include "pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <openvino/opsets/opset13.hpp>
#include <string_view>

#include "utils.hpp"

namespace ov::genai {
namespace {

using Stage = ov::InferRequest;
using KV = std::array<ov::Tensor, 2>;
using Cache = std::map<size_t, KV>;

ov::Tensor sequence(const ov::Tensor& tensor, size_t begin, size_t end) {
    return ov::Tensor(tensor, {0, begin, 0}, {1, end, tensor.get_shape()[2]});
}

ov::Tensor last(const ov::Tensor& tensor) {
    const size_t size = tensor.get_shape()[1];
    return sequence(tensor, size - 1, size);
}

ov::Tensor join(const std::vector<ov::Tensor>& tensors) {
    const size_t total =
        std::accumulate(tensors.begin(), tensors.end(), size_t{0}, [](size_t count, const ov::Tensor& t) {
            return count + t.get_shape()[1];
        });
    ov::Tensor output(ov::element::f32, {1, total, tensors.front().get_shape()[2]});
    size_t begin = 0;
    for (const auto& tensor : tensors) {
        const size_t end = begin + tensor.get_shape()[1];
        if (end != begin) {
            auto dst = sequence(output, begin, end);
            tensor.copy_to(dst);
        }
        begin = end;
    }
    return output;
}

ov::Tensor kv_range(const ov::Tensor& tensor, size_t begin, size_t end) {
    auto shape = tensor.get_shape();
    shape[3] = end;
    return ov::Tensor(tensor, {0, 0, 0, begin, 0}, shape);
}

ov::Tensor join_kv(const ov::Tensor& old, const ov::Tensor& added) {
    auto shape = old.get_shape();
    const size_t past = shape[3];
    const size_t next = added.get_shape()[3];
    const size_t width = shape[4];
    shape[3] += next;
    ov::Tensor output(ov::element::f32, shape);
    const auto copy = [&](const ov::Tensor& source, size_t begin, size_t count) {
        if (!count) {
            return;
        }
        const auto stride = source.get_strides();
        const float* data = source.data<float>();
        float* target = output.data<float>();
        for (size_t layer = 0; layer < shape[0]; ++layer) {
            for (size_t head = 0; head < shape[2]; ++head) {
                const size_t from = (layer * stride[0] + head * stride[2]) / sizeof(float);
                const size_t to = ((layer * shape[2] + head) * shape[3] + begin) * width;
                std::copy_n(data + from, count * width, target + to);
            }
        }
    };
    copy(old, 0, past);
    copy(added, past, next);
    return output;
}

std::string strip(std::string text) {
    const auto first = text.find_first_not_of(" \r\n\t");
    if (first == std::string::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(" \r\n\t") - first + 1);
}

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream input(path);
    OPENVINO_ASSERT(input.is_open(), "Cannot open ", path);
    return nlohmann::json::parse(input);
}

std::shared_ptr<ov::Model> stateful_readout(ov::Core& core, const std::filesystem::path& folder, size_t groups) {
    namespace ops = ov::opset13;
    const auto first = core.read_model(folder / "text_0.xml");
    const auto shared = first->get_parameters();
    const auto past = std::make_shared<ops::Parameter>(ov::element::i64, ov::Shape{1});
    const auto zero = ops::Constant::create(ov::element::i64, {1}, {0});
    const auto one = ops::Constant::create(ov::element::i64, {1}, {1});
    const auto time_axis = ops::Constant::create(ov::element::i64, {1}, {3});
    ov::SinkVector updates;
    ov::Output<ov::Node> hidden = shared[0]->output(0);
    for (size_t group = 0; group < groups; ++group) {
        const auto graph = group == 0 ? first : core.read_model(folder / ("text_" + std::to_string(group) + ".xml"));
        const auto inputs = graph->get_parameters();
        const auto outputs = graph->get_results();
        if (group > 0) {
            inputs[0]->output(0).replace(hidden);
            inputs[1]->output(0).replace(shared[1]->output(0));
            inputs[2]->output(0).replace(shared[2]->output(0));
        }
        for (size_t i = 0; i < 2; ++i) {
            const auto& cache = inputs[i + 3];
            const auto shape = cache->get_partial_shape();
            ov::Shape empty;
            for (size_t dimension = 0; dimension < 5; ++dimension) {
                empty.push_back(dimension == 3 ? 0 : shape[dimension].get_length());
            }
            const auto type = cache->get_element_type();
            const auto state = std::make_shared<ov::op::util::Variable>(
                ov::op::util::VariableInfo{shape, type, "photon_readout_" + std::to_string(group * 2 + i)});
            const auto initial = ops::Constant::create(type, empty, {0.0f});
            const auto saved = std::make_shared<ops::ReadValue>(initial, state);
            // History replay retains only the prompt prefix before appending recomputed tokens.
            const auto prefix = std::make_shared<ops::Slice>(saved, zero, past, one, time_axis);
            cache->output(0).replace(prefix->output(0));
            const auto next =
                std::make_shared<ops::Concat>(ov::OutputVector{prefix, outputs[i + 1]->input_value(0)}, 3);
            updates.push_back(std::make_shared<ops::Assign>(next, state));
        }
        hidden = outputs[0]->input_value(0);
    }
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ops::Result>(hidden)},
                                       updates,
                                       ov::ParameterVector{shared[0], shared[1], shared[2], past},
                                       "photon_readout");
}

std::shared_ptr<ov::Model> readout_embedding(const std::shared_ptr<ov::Model>& readout,
                                             const std::shared_ptr<ov::Model>& embed) {
    auto token = readout->get_results().front()->input_value(0);
    embed->get_parameters().front()->output(0).replace(token);
    auto hidden = embed->get_results().front()->input_value(0);
    return std::make_shared<ov::Model>(ov::OutputVector{token, hidden},
                                       readout->get_parameters(),
                                       "photon_token_and_embedding");
}

struct Config {
    size_t window, windows_per_block, bands, slots, history, heads, head_dim, fft, hop;
    int64_t audio_token_id;
    std::string audio_token, prompt, weight_format;
    std::vector<size_t> chunks, layers;
    std::vector<int64_t> eos;

    explicit Config(const std::filesystem::path& folder) {
        const auto data = read_json(folder / "model.json");
        OPENVINO_ASSERT(data.at("format") == 1, "Unsupported Photon IR format");
        window = data.at("audio_window");
        windows_per_block = data.at("audio_windows_per_block");
        slots = data.at("acoustic_slots");
        history = data.at("local_history");
        heads = data.at("kv_heads");
        head_dim = data.at("head_dim");
        fft = data.at("n_fft");
        hop = data.at("hop_length");
        audio_token_id = data.at("audio_token_id");
        audio_token = data.at("audio_token").get<std::string>();
        prompt = data.at("prompt").get<std::string>();
        weight_format = data.value("weight_format", "");
        chunks = data.at("chunks").get<std::vector<size_t>>();
        layers = data.at("layer_counts").get<std::vector<size_t>>();
        eos = data.at("eos").get<std::vector<int64_t>>();
        bands = read_json(folder / "config.json").at("photon_mel_bands");
        const std::string legacy = "language Japanese<asr_text>";
        if (prompt.size() >= legacy.size() &&
            prompt.compare(prompt.size() - legacy.size(), legacy.size(), legacy) == 0) {
            prompt.resize(prompt.size() - legacy.size());
        }
        OPENVINO_ASSERT(window && windows_per_block && bands && slots && history && heads && head_dim && fft && hop &&
                            !eos.empty() && !audio_token.empty() && !chunks.empty() &&
                            2 * chunks.size() == layers.size() &&
                            std::all_of(chunks.begin(),
                                        chunks.end(),
                                        [](size_t n) {
                                            return n > 0;
                                        }) &&
                            std::all_of(layers.begin(),
                                        layers.end(),
                                        [](size_t n) {
                                            return n > 0;
                                        }),
                        "Invalid Photon model configuration");
    }
};

class PhotonASR final : public ASRPipelineImplBase {
public:
    PhotonASR(const std::filesystem::path& folder, const std::string& device, const ov::AnyMap& properties)
        : ASRPipelineImplBase(folder),
          m_config(folder) {
        OPENVINO_ASSERT(device == "CPU" || device == "GPU" || device.rfind("GPU.", 0) == 0,
                        "Photon ASR requires CPU or GPU");
        auto options = properties;
        erase_allowed_asr_ctor_properties(options);
        if (device.rfind("GPU", 0) == 0 && m_config.weight_format == "int4_asym" &&
            !options.count(ov::hint::inference_precision.name())) {
            options[ov::hint::inference_precision.name()] = ov::element::f16;
        }
        if (!options.count(ov::hint::inference_precision.name())) {
            options[ov::hint::inference_precision.name()] = ov::element::f32;
        }
        auto& core = utils::singleton_core();
        m_features = core.compile_model(folder / "photon_features.xml",
                                        "CPU",
                                        {{ov::hint::inference_precision.name(), ov::element::f32}})
                         .create_infer_request();
        auto compile = [&](const std::string& name) {
            return core.compile_model(folder / (name + ".xml"), device, options).create_infer_request();
        };
        for (const auto* name : {"audio_frontend", "audio_encoder", "embed", "norm", "pack"}) {
            m_graphs.emplace(name, compile(name));
        }
        for (size_t group = 0; group < m_config.layers.size(); ++group) {
            m_layers.push_back(compile("text_" + std::to_string(group)));
        }
        for (size_t level = 0; level < m_config.chunks.size(); ++level) {
            m_converters.push_back(compile("convert_" + std::to_string(level)));
        }
        if (device.rfind("GPU", 0) == 0) {
            try {
                m_finish = core.compile_model(readout_embedding(core.read_model(folder / "readout.xml"),
                                                                core.read_model(folder / "embed.xml")),
                                              device,
                                              options)
                               .create_infer_request();
            } catch (const ov::Exception&) {
                // Fall back to the separate readout and embedding stages.
            }
            if (m_config.weight_format == "int4_asym" &&
                options.at(ov::hint::inference_precision.name()).as<ov::element::Type>() == ov::element::f16) {
                try {
                    m_device_readout =
                        core.compile_model(stateful_readout(core, folder, m_layers.size()), device, options);
                } catch (const ov::Exception&) {
                    // Fall back to explicit KV inputs on GPU plugins without this stateful graph.
                }
            }
        }
        if (!m_finish) {
            m_graphs.emplace("readout", compile("readout"));
        }
        m_constants = core.read_model(folder / "photon_constants.xml");
        const auto results = m_constants->get_results();
        OPENVINO_ASSERT(results.size() == 2, "Invalid Photon constants graph");
        const auto start = ov::as_type_ptr<ov::op::v0::Constant>(results[0]->get_input_node_shared_ptr(0));
        const auto gain = ov::as_type_ptr<ov::op::v0::Constant>(results[1]->get_input_node_shared_ptr(0));
        OPENVINO_ASSERT(start && gain, "Missing Photon start/gain constants");
        m_start = start->get_tensor_view();
        m_gain = gain->get_tensor_view();
        OPENVINO_ASSERT(m_start.get_element_type() == ov::element::f32 &&
                            m_gain.get_element_type() == ov::element::f32 && m_start.get_size() == m_gain.get_size(),
                        "Invalid Photon start and gain tensors");
        m_generation_config.max_new_tokens = 96;
        m_generation_config.set_eos_token_id(m_config.eos.front());
    }

    ASRDecodedResults generate(const AudiosView& audios,
                               const std::optional<ASRGenerationConfig>& config,
                               const std::shared_ptr<StreamerBase> streamer) override {
        const auto started = std::chrono::steady_clock::now();
        const auto& audio = get_single_audio(audios);
        const auto generation = config.value_or(m_generation_config);
        OPENVINO_ASSERT(!generation.return_timestamps && !generation.word_timestamps && !generation.language &&
                            !generation.initial_prompt && !generation.hotwords && !generation.context &&
                            (!generation.task || *generation.task == "transcribe") && !generation.do_sample &&
                            generation.num_beams == 1 && generation.num_return_sequences == 1,
                        "Photon supports greedy transcription with automatic language detection");
        ASRDecodedResults results;
        results.perf_metrics.load_time = m_load_time_ms;
        std::string transcript, language;
        if (!audio.empty()) {
            const auto encoded = encode(audio);
            const auto context = prompt(encoded);
            const auto acoustic = pool(encoded);
            const auto limit = generation.get_max_new_tokens(context.get_shape()[1]);
            std::vector<int64_t> tokens;
            try {
                tokens = decode(context, acoustic, limit, results.perf_metrics.raw_metrics.m_new_token_times);
            } catch (const ov::Exception& error) {
                const std::string_view message{error.what()};
                if (!m_device_readout ||
                    message.find("variable.get_layout() == instance.get_output_layout()") == std::string_view::npos) {
                    throw;
                }
                // Invalidate the failed stateful optimization. The stateless GPU stacks can replay the same input.
                m_device_readout = {};
                results.perf_metrics.raw_metrics.m_new_token_times.clear();
                tokens = decode(context, acoustic, limit, results.perf_metrics.raw_metrics.m_new_token_times);
            }
            transcript = tokens.empty() ? std::string{} : strip(m_tokenizer.decode(tokens));
            const std::string marker = "<asr_text>";
            const auto separator = transcript.find(marker);
            if (separator != std::string::npos) {
                auto header = strip(transcript.substr(0, separator));
                if (header.rfind("language ", 0) == 0) {
                    language = header.substr(9);
                }
                transcript = language == "None" ? std::string{} : strip(transcript.substr(separator + marker.size()));
            }
        }
        if (streamer) {
            if (!transcript.empty()) {
                const auto ids = m_tokenizer.encode(transcript, ov::genai::add_special_tokens(false)).input_ids;
                const auto* data = ids.data<int64_t>();
                streamer->write(std::vector<int64_t>(data, data + ids.get_size()));
            }
            streamer->end();
        }
        auto& raw = results.perf_metrics.raw_metrics;
        raw.m_batch_sizes.assign(raw.m_new_token_times.size(), 1);
        results.texts.push_back(std::move(transcript));
        results.languages.push_back(std::move(language));
        results.scores.push_back(0.0f);
        results.perf_metrics.raw_metrics.generate_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - started));
        results.perf_metrics.evaluate_statistics(started);
        return results;
    }

private:
    Config m_config;
    Stage m_features;
    std::map<std::string, Stage> m_graphs;
    std::vector<Stage> m_layers, m_converters;
    ov::CompiledModel m_device_readout;
    Stage m_finish;
    std::shared_ptr<ov::Model> m_constants;
    ov::Tensor m_start, m_gain;

    static ov::Tensor infer(Stage& stage, const std::vector<ov::Tensor>& inputs) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            if (input.is_continuous()) {
                stage.set_input_tensor(i, input);
            } else {
                ov::Tensor contiguous(input.get_element_type(), input.get_shape());
                input.copy_to(contiguous);
                stage.set_input_tensor(i, contiguous);
            }
        }
        stage.infer();
        const auto output = stage.get_output_tensor(0);
        ov::Tensor copy(output.get_element_type(), output.get_shape());
        output.copy_to(copy);
        return copy;
    }

    ov::Tensor encode(const std::vector<float>& audio);
    ov::Tensor prompt(const ov::Tensor& audio);
    ov::Tensor pool(const ov::Tensor& audio) const;
    ov::Tensor stack(size_t group, const ov::Tensor& hidden, size_t position, Cache& cache, Stage& stage);
    ov::Tensor apply_readout(const ov::Tensor& hidden,
                             size_t position,
                             size_t past,
                             Cache& cache,
                             Stage& device_readout);
    std::vector<int64_t> decode(const ov::Tensor& prompt,
                                const ov::Tensor& acoustic,
                                size_t limit,
                                std::vector<TimePoint>& token_times);
};

ov::Tensor PhotonASR::encode(const std::vector<float>& samples) {
    std::vector<float> padded;
    if (samples.size() < m_config.fft) {
        padded = samples;
        padded.resize(m_config.fft, 0.0f);
    }
    const auto& audio = padded.empty() ? samples : padded;
    const size_t frames = audio.size() / m_config.hop;
    ov::Tensor waveform(ov::element::f32, {frames, m_config.fft});
    auto* raw_frames = waveform.data<float>();
    const auto length = static_cast<int64_t>(audio.size());
    const auto half = static_cast<int64_t>(m_config.fft / 2);
    for (size_t row = 0; row < frames; ++row) {
        for (size_t col = 0; col < m_config.fft; ++col) {
            auto index = static_cast<int64_t>(row * m_config.hop + col) - half;
            if (index < 0) {
                index = -index;
            } else if (index >= length) {
                index = 2 * length - 2 - index;
            }
            raw_frames[row * m_config.fft + col] = audio[static_cast<size_t>(index)];
        }
    }
    const auto mel = infer(m_features, {waveform});
    const size_t width = std::min(frames, m_config.window);
    const size_t windows = (frames + m_config.window - 1) / m_config.window;
    OPENVINO_ASSERT(windows > 0, "Photon audio contains no feature frames");
    ov::Tensor input(ov::element::f32, {windows, 1, m_config.bands, width});
    auto* data = input.data<float>();
    std::fill_n(data, input.get_size(), 0.0f);
    std::vector<size_t> lengths;
    for (size_t row = 0; row < windows; ++row) {
        const size_t begin = row * m_config.window;
        const size_t count = std::min(width, frames - begin);
        lengths.push_back((count + 7) / 8);
        for (size_t band = 0; band < m_config.bands; ++band) {
            std::copy_n(mel.data<float>() + band * frames + begin, count, data + (row * m_config.bands + band) * width);
        }
    }
    const auto packed = infer(m_graphs.at("audio_frontend"), {input});
    const auto shape = packed.get_shape();
    const auto total = std::accumulate(lengths.begin(), lengths.end(), size_t{0});
    ov::Tensor hidden(ov::element::f32, {total, shape[2]});
    auto* output = hidden.data<float>();
    for (size_t row = 0; row < lengths.size(); ++row) {
        const auto count = lengths[row] * shape[2];
        std::copy_n(packed.data<float>() + row * shape[1] * shape[2], count, output);
        output += count;
    }
    const size_t block = shape[1] * m_config.windows_per_block;
    std::vector<int32_t> boundary;
    for (size_t index = 0; index < total; index += block) {
        boundary.push_back(static_cast<int32_t>(index));
    }
    boundary.push_back(static_cast<int32_t>(total));
    ov::Tensor offsets(ov::element::i32, {boundary.size()});
    std::copy(boundary.begin(), boundary.end(), offsets.data<int32_t>());
    return infer(m_graphs.at("audio_encoder"), {hidden, offsets});
}

ov::Tensor PhotonASR::prompt(const ov::Tensor& audio) {
    const auto frames = audio.get_shape()[0];
    auto text = m_config.prompt;
    const auto offset = text.find(m_config.audio_token);
    OPENVINO_ASSERT(offset != std::string::npos, "Missing Photon audio placeholder");
    std::string placeholders;
    for (size_t frame = 0; frame < frames; ++frame) {
        placeholders += m_config.audio_token;
    }
    text.replace(offset, m_config.audio_token.size(), placeholders);
    const auto ids = m_tokenizer.encode(text, ov::genai::add_special_tokens(false)).input_ids;
    auto result = infer(m_graphs.at("embed"), {ids});
    const auto width = result.get_shape()[2];
    size_t frame = 0;
    for (size_t i = 0; i < ids.get_size(); ++i) {
        if (ids.data<int64_t>()[i] == m_config.audio_token_id) {
            OPENVINO_ASSERT(frame < frames);
            std::copy_n(audio.data<float>() + frame++ * width, width, result.data<float>() + i * width);
        }
    }
    OPENVINO_ASSERT(frame == frames, "Tokenizer did not retain the Photon audio placeholders");
    return result;
}

ov::Tensor PhotonASR::pool(const ov::Tensor& audio) const {
    const auto frames = audio.get_shape()[0];
    const auto width = audio.get_shape()[1];
    const auto slots = m_config.slots;
    ov::Tensor output(ov::element::f32, {1, slots, width});
    for (size_t slot = 0; slot < slots; ++slot) {
        const auto begin = slot * frames / slots;
        const auto end = ((slot + 1) * frames + slots - 1) / slots;
        for (size_t col = 0; col < width; ++col) {
            float sum = 0;
            for (size_t frame = begin; frame < end; ++frame) {
                sum += audio.data<float>()[frame * width + col];
            }
            output.data<float>()[slot * width + col] = sum / static_cast<float>(end - begin);
        }
    }
    return output;
}

std::pair<ov::Tensor, ov::Tensor> attention_inputs(size_t length, size_t position, size_t past) {
    ov::Tensor positions(ov::element::i64, {length});
    std::iota(positions.data<int64_t>(), positions.data<int64_t>() + length, static_cast<int64_t>(position));
    ov::Tensor mask(ov::element::f32, {1, 1, length, past + length});
    for (size_t row = 0; row < length; ++row) {
        auto* output = mask.data<float>() + row * (past + length);
        std::fill_n(output, past + row + 1, 0.0f);
        std::fill(output + past + row + 1, output + past + length, std::numeric_limits<float>::lowest());
    }
    return {positions, mask};
}

ov::Tensor PhotonASR::stack(size_t group, const ov::Tensor& hidden, size_t offset, Cache& cache, Stage& stage) {
    auto it = cache.find(group);
    if (it == cache.end()) {
        const ov::Shape shape{m_config.layers[group], 1, m_config.heads, 0, m_config.head_dim};
        it = cache.emplace(group, KV{ov::Tensor(ov::element::f32, shape), ov::Tensor(ov::element::f32, shape)}).first;
    }
    auto& states = it->second;
    const auto length = hidden.get_shape()[1];
    const auto past = states[0].get_shape()[3];
    const auto [positions, mask] = attention_inputs(length, offset, past);
    auto result = infer(stage, {hidden, positions, mask, states[0], states[1]});
    states = {join_kv(states[0], stage.get_output_tensor(1)), join_kv(states[1], stage.get_output_tensor(2))};
    return result;
}

ov::Tensor PhotonASR::apply_readout(const ov::Tensor& hidden,
                                    size_t position,
                                    size_t past,
                                    Cache& cache,
                                    Stage& device_readout) {
    if (device_readout) {
        const auto [positions, mask] = attention_inputs(hidden.get_shape()[1], position, past);
        ov::Tensor prefix(ov::element::i64, {1});
        prefix.data<int64_t>()[0] = static_cast<int64_t>(past);
        return infer(device_readout, {hidden, positions, mask, prefix});
    }
    auto output = hidden;
    for (size_t group = 0; group < m_layers.size(); ++group) {
        output = stack(group, output, position, cache, m_layers[group]);
    }
    return output;
}

std::vector<int64_t> PhotonASR::decode(const ov::Tensor& prompt,
                                       const ov::Tensor& acoustic,
                                       size_t limit,
                                       std::vector<TimePoint>& token_times) {
    const size_t depth = m_config.chunks.size();
    const size_t prompt_length = prompt.get_shape()[1];
    const size_t acoustic_length = acoustic.get_shape()[1];
    const auto anchor = last(prompt);
    const auto prefill = sequence(prompt, 0, prompt_length - 1);
    Cache readout, upper;
    // GPU variable layouts belong to an inference request. Start each preview or final with a fresh one.
    auto device_readout = m_device_readout ? m_device_readout.create_infer_request() : Stage{};
    apply_readout(prefill, 0, 0, readout, device_readout);
    size_t readout_length = prompt_length - 1;

    const ov::Tensor empty(ov::element::f32, {1, 0, anchor.get_shape()[2]});
    auto context = m_start;
    auto summary = empty;
    auto consumed = anchor;
    std::vector<ov::Tensor> pending(depth, empty), reconstructed(depth), recent;
    // At a leaf boundary the parent consumes its own reconstruction. It does not
    // consume the final token of the previous leaf. Its next conditioned leaf
    // prefix can therefore run alongside the current leaf's autoregressive steps.
    const size_t leaf_group = 2 * depth - 1;
    auto reconstruct =
        [&](size_t level, const ov::Tensor& parent, const ov::Tensor& children, Cache& cache, Stage& request) {
            const size_t group = leaf_group - level;
            const auto state = cache.find(group);
            const size_t past = state == cache.end() ? 0 : state->second[0].get_shape()[3];
            ov::Tensor current;
            if (past > acoustic_length) {
                current = last(children);
            } else {
                const auto condition = infer(m_converters[level], {parent});
                current = past ? join({condition, children}) : join({acoustic, condition, children});
            }
            return last(stack(group, current, past, cache, request));
        };
    auto trim = [&](KV& states) {
        for (auto& state : states) {
            state = kv_range(state, 0, acoustic_length);
        }
    };

    Cache parents;
    size_t completed = 0;
    // The readout on the foreground thread also uses m_layers on the stateless path.
    std::map<size_t, Stage> background;
    const auto first_chunk_steps = std::max<size_t>(1, m_config.chunks[0] - 1);
    const bool lookahead = depth > 1 && limit > first_chunk_steps;
    if (lookahead) {
        for (size_t level = 0; level < depth; ++level) {
            const size_t group = leaf_group - level;
            background.emplace(group, m_layers[group].get_compiled_model().create_infer_request());
        }
        background.emplace(depth - 1, m_layers[depth - 1].get_compiled_model().create_infer_request());
    }
    auto update_top = [&](Stage& request) {
        ov::Tensor flat(ov::element::f32, {1, 1, summary.get_size()});
        std::copy_n(summary.data<float>(), summary.get_size(), flat.data<float>());
        context = stack(depth - 1, infer(m_graphs.at("pack"), {flat}), completed++, upper, request);
        summary = empty;
    };
    struct Leaf {
        ov::Tensor prediction;
        Cache cache;
    };
    auto prepare_leaf = [&](size_t dirty, const ov::Tensor& initial, Cache cache, bool ahead) {
        auto parent = dirty + 1 == depth ? context : reconstructed[dirty + 1];
        for (size_t level = dirty + 1; level-- > 0;) {
            const size_t group = leaf_group - level;
            parent = reconstruct(level,
                                 parent,
                                 level ? pending[level] : initial,
                                 level ? parents : cache,
                                 ahead ? background.at(group) : m_layers[group]);
            if (level) {
                reconstructed[level] = parent;
            }
        }
        return Leaf{parent, std::move(cache)};
    };
    auto next_leaf = [&](Cache prefix) {
        size_t dirty = 1;
        for (; dirty < depth; ++dirty) {
            pending[dirty] = join({pending[dirty], reconstructed[dirty]});
            if (dirty + 1 == depth) {
                summary = join({summary, reconstructed[dirty]});
            }
            if (pending[dirty].get_shape()[1] < m_config.chunks[dirty]) {
                break;
            }
            if (dirty + 1 == depth) {
                update_top(background.at(depth - 1));
            }
            pending[dirty] = empty;
            trim(parents.at(leaf_group - dirty));
            if (dirty + 1 == depth) {
                break;
            }
        }
        return prepare_leaf(dirty, empty, std::move(prefix), true);
    };

    std::future<Leaf> upcoming;
    Leaf leaf;
    size_t remaining = first_chunk_steps;
    bool chunk_start = true;
    std::vector<int64_t> tokens;
    for (size_t step = 0; step < limit; ++step) {
        if (chunk_start) {
            if (!step) {
                leaf = prepare_leaf(depth - 1, anchor, {}, false);
            } else if (depth == 1) {
                trim(leaf.cache.at(leaf_group));
                leaf = prepare_leaf(0, empty, std::move(leaf.cache), false);
            } else {
                leaf = upcoming.get();
            }
            if (lookahead && limit - step > remaining) {
                auto prefix = leaf.cache;
                trim(prefix.at(leaf_group));
                upcoming = std::async(std::launch::async, next_leaf, std::move(prefix));
            }
        } else {
            const auto past = leaf.cache.at(leaf_group)[0].get_shape()[3];
            leaf.prediction = last(stack(leaf_group, consumed, past, leaf.cache, m_layers[leaf_group]));
        }
        const auto& prediction = leaf.prediction;
        const auto normalized = infer(m_graphs.at("norm"), {prediction});
        ov::Tensor hidden(ov::element::f32, normalized.get_shape());
        for (size_t i = 0; i < hidden.get_size(); ++i) {
            hidden.data<float>()[i] = consumed.data<float>()[i] + m_gain.data<float>()[i] * normalized.data<float>()[i];
        }
        if (step > 0) {
            recent.push_back(hidden);
            if (recent.size() > m_config.history) {
                recent.erase(recent.begin());
            }
            if (step > m_config.history && step % m_config.chunks[0] == 0) {
                for (auto& entry : readout) {
                    for (auto& state : entry.second) {
                        state = kv_range(state, 0, prompt_length);
                    }
                }
                readout_length = prompt_length;
                hidden = join(recent);
            }
        }
        const size_t absolute = prompt_length + step - hidden.get_shape()[1];
        const auto query_length = hidden.get_shape()[1];
        hidden = apply_readout(hidden, absolute, readout_length, readout, device_readout);
        readout_length += query_length;
        const auto ids = m_finish ? infer(m_finish, {hidden}) : infer(m_graphs.at("readout"), {hidden});
        const auto token = ids.data<int64_t>()[0];
        if (std::find(m_config.eos.begin(), m_config.eos.end(), token) != m_config.eos.end()) {
            break;
        }
        tokens.push_back(token);
        token_times.push_back(std::chrono::steady_clock::now());
        if (step + 1 == limit) {
            break;
        }

        consumed = m_finish ? m_finish.get_output_tensor(1) : infer(m_graphs.at("embed"), {ids});
        chunk_start = --remaining == 0;
        if (depth == 1) {
            summary = join({summary, prediction});
            if (chunk_start) {
                update_top(m_layers[0]);
            }
        }
        if (chunk_start) {
            remaining = m_config.chunks[0];
        }
    }
    return tokens;
}

}  // namespace

std::unique_ptr<ASRPipelineImplBase> create_photon_asr_pipeline(const std::filesystem::path& models_path,
                                                                const std::string& device,
                                                                const ov::AnyMap& properties) {
    return std::make_unique<PhotonASR>(models_path, device, properties);
}

}  // namespace ov::genai
