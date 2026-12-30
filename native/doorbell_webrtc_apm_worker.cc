#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "modules/audio_processing/include/audio_processing.h"

namespace {

constexpr int kSampleRate = 16000;
constexpr int kFrameMs = 10;
constexpr int kFrameSamples = kSampleRate * kFrameMs / 1000;

using json = nlohmann::json;

constexpr char kBase64Chars[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

constexpr std::array<int8_t, 256> make_base64_decode_table() {
  std::array<int8_t, 256> table{};
  for (size_t i = 0; i < table.size(); ++i) {
    table[i] = -1;
  }
  for (int i = 0; i < 64; ++i) {
    table[static_cast<uint8_t>(kBase64Chars[i])] = static_cast<int8_t>(i);
  }
  return table;
}

constexpr std::array<int8_t, 256> kBase64DecodeTable = make_base64_decode_table();

std::string base64_encode(const std::vector<uint8_t>& input) {
  std::string output;
  output.reserve(((input.size() + 2) / 3) * 4);
  int val = 0;
  int valb = -6;
  for (uint8_t c : input) {
    val = (val << 8) + c;
    valb += 8;
    while (valb >= 0) {
      output.push_back(kBase64Chars[(val >> valb) & 0x3F]);
      valb -= 6;
    }
  }
  if (valb > -6) {
    output.push_back(kBase64Chars[((val << 8) >> (valb + 8)) & 0x3F]);
  }
  while (output.size() % 4) {
    output.push_back('=');
  }
  return output;
}

std::vector<uint8_t> base64_decode(const std::string& input) {
  std::vector<uint8_t> output;
  output.reserve((input.size() * 3) / 4);
  int val = 0;
  int valb = -8;
  for (uint8_t c : input) {
    int8_t decoded = kBase64DecodeTable[c];
    if (decoded == -1) {
      if (c == '=') {
        break;
      }
      continue;
    }
    val = (val << 6) + decoded;
    valb += 6;
    if (valb >= 0) {
      output.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return output;
}

int16_t clamp_sample(double value) {
  return static_cast<int16_t>(
      std::max(-32768.0, std::min(32767.0, std::round(value))));
}

std::vector<int16_t> bytes_to_samples(const std::vector<uint8_t>& bytes) {
  std::vector<int16_t> samples;
  samples.reserve(bytes.size() / 2);
  for (size_t i = 0; i + 1 < bytes.size(); i += 2) {
    uint16_t raw = static_cast<uint16_t>(bytes[i]) |
                   (static_cast<uint16_t>(bytes[i + 1]) << 8);
    samples.push_back(static_cast<int16_t>(raw));
  }
  return samples;
}

std::vector<uint8_t> samples_to_bytes(const std::vector<int16_t>& samples) {
  std::vector<uint8_t> bytes;
  bytes.reserve(samples.size() * 2);
  for (int16_t sample : samples) {
    uint16_t raw = static_cast<uint16_t>(sample);
    bytes.push_back(static_cast<uint8_t>(raw & 0xFF));
    bytes.push_back(static_cast<uint8_t>((raw >> 8) & 0xFF));
  }
  return bytes;
}

// Stateful 45-tap Blackman-windowed sinc polyphase 2/3 FIR decimator (24 kHz -> 16 kHz).
// Prototype fc = 6.8 kHz @ 48 kHz effective rate: flat passband (<= 0.01 dB @ 4 kHz),
// -85 dB stopband attenuation at 10.5 kHz so high-band TTS sibilants cannot alias into AEC.
class Polyphase24kTo16kResampler {
 public:
  static constexpr size_t kPhase0Len = 23;
  static constexpr size_t kPhase1Len = 22;
  static constexpr size_t kHistLen = kPhase0Len;

  static constexpr std::array<float, kPhase0Len> kPhase0 = {
      -0.000000000f, -0.000208210f, -0.000356328f, 0.003212206f, -0.000759978f,
      -0.013726598f, 0.013189363f,  0.034019515f,  -0.063175263f, -0.056562858f,
      0.301063475f,  0.566609351f,  0.301063475f,  -0.056562858f, -0.063175263f,
      0.034019515f,  0.013189363f,  -0.013726598f, -0.000759978f, 0.003212206f,
      -0.000356328f, -0.000208210f, -0.000000000f,
  };
  static constexpr std::array<float, kPhase1Len> kPhase1 = {
      -0.000008766f, -0.000549632f, 0.001091264f, 0.003494230f, -0.008699098f,
      -0.007050940f, 0.034478972f,  -0.003127208f, -0.099516132f, 0.089316740f,
      0.490570573f,  0.490570573f,  0.089316740f,  -0.099516132f, -0.003127208f,
      0.034478972f,  -0.007050940f, -0.008699098f, 0.003494230f,  0.001091264f,
      -0.000549632f, -0.000008766f,
  };

  Polyphase24kTo16kResampler() { reset(); }

  void reset() {
    hist_.fill(0.0f);
    write_pos_ = 0;
    phase_ = 0;
    pending_skip_ = 0;
  }

  std::vector<int16_t> process(const std::vector<int16_t>& input) {
    std::vector<int16_t> output;
    output.reserve((input.size() * 2 + 2) / 3);
    for (int16_t sample : input) {
      hist_[write_pos_] = static_cast<float>(sample);
      write_pos_ = (write_pos_ + 1) % kHistLen;
      if (pending_skip_ > 0) {
        pending_skip_ -= 1;
        continue;
      }
      double acc = 0.0;
      if (phase_ == 0) {
        for (size_t j = 0; j < kPhase0Len; ++j) {
          size_t idx = (write_pos_ + kHistLen - 1 - j) % kHistLen;
          acc += static_cast<double>(kPhase0[j]) * static_cast<double>(hist_[idx]);
        }
        phase_ = 1;
        pending_skip_ = 0;  // Next output consumes 1 input step later (3*q + 1)
      } else {
        for (size_t j = 0; j < kPhase1Len; ++j) {
          size_t idx = (write_pos_ + kHistLen - 1 - j) % kHistLen;
          acc += static_cast<double>(kPhase1[j]) * static_cast<double>(hist_[idx]);
        }
        phase_ = 0;
        pending_skip_ = 1;  // Next output consumes 2 input steps later (3*(q+1))
      }
      output.push_back(clamp_sample(acc));
    }
    return output;
  }

 private:
  std::array<float, kHistLen> hist_{};
  size_t write_pos_ = 0;
  int phase_ = 0;
  int pending_skip_ = 0;
};

std::vector<int16_t> resample_linear(
    const std::vector<int16_t>& input,
    int input_rate,
    int output_rate) {
  if (input_rate == output_rate || input.empty()) {
    return input;
  }
  if (input_rate <= 0 || output_rate <= 0 || input.size() < 2) {
    return input;
  }
  size_t output_count = std::max<size_t>(
      1, static_cast<size_t>(std::llround(input.size() * static_cast<double>(output_rate) /
                                          static_cast<double>(input_rate))));
  std::vector<int16_t> output;
  output.reserve(output_count);
  for (size_t i = 0; i < output_count; ++i) {
    double source_position =
        i * static_cast<double>(input_rate) / static_cast<double>(output_rate);
    size_t left = std::min(input.size() - 1, static_cast<size_t>(std::floor(source_position)));
    size_t right = std::min(input.size() - 1, left + 1);
    double fraction = source_position - static_cast<double>(left);
    output.push_back(clamp_sample(input[left] * (1.0 - fraction) + input[right] * fraction));
  }
  return output;
}

int peak(const std::vector<int16_t>& samples) {
  int result = 0;
  for (int16_t sample : samples) {
    result = std::max(result, std::abs(static_cast<int>(sample)));
  }
  return result;
}

int rms(const std::vector<int16_t>& samples) {
  if (samples.empty()) {
    return 0;
  }
  long double sum = 0.0;
  for (int16_t sample : samples) {
    long double value = static_cast<long double>(sample);
    sum += value * value;
  }
  return static_cast<int>(std::llround(std::sqrt(sum / samples.size())));
}

double erle_db(int capture_rms, int output_rms) {
  if (capture_rms <= 0 || output_rms <= 0) {
    return 0.0;
  }
  return 20.0 * std::log10(static_cast<double>(capture_rms) /
                           static_cast<double>(output_rms));
}

std::vector<int16_t> pad_frame(const std::vector<int16_t>& samples, size_t offset) {
  std::vector<int16_t> frame(kFrameSamples, 0);
  size_t available = offset < samples.size() ? samples.size() - offset : 0;
  size_t count = std::min<size_t>(kFrameSamples, available);
  std::copy(samples.begin() + offset, samples.begin() + offset + count, frame.begin());
  return frame;
}

class WebRtcApmWorker {
 public:
  explicit WebRtcApmWorker(int stream_delay_ms)
      : stream_delay_ms_(std::clamp(stream_delay_ms, 0, 500)) {
    apm_ = create_processor(true);
  }

  ~WebRtcApmWorker() {
    if (!apm_) {
      return;
    }
    apm_->Release();
    apm_ = nullptr;
  }

 private:
  webrtc::AudioProcessing* create_processor(bool echo_canceller_enabled) {
    webrtc::AudioProcessing* processor = webrtc::AudioProcessingBuilder().Create();
    if (!processor) {
      throw std::runtime_error("audio_processing_create_failed");
    }
    webrtc::AudioProcessing::Config config;
    config.echo_canceller.enabled = echo_canceller_enabled;
    config.echo_canceller.mobile_mode = false;
    config.echo_canceller.enforce_high_pass_filtering = true;
    config.high_pass_filter.enabled = true;
    config.noise_suppression.enabled = true;
    config.noise_suppression.level =
        webrtc::AudioProcessing::Config::NoiseSuppression::kHigh;
    config.transient_suppression.enabled = false;
    config.voice_detection.enabled = true;
    config.residual_echo_detector.enabled = echo_canceller_enabled;
    config.level_estimation.enabled = true;
    config.gain_controller1.enabled = false;
    config.gain_controller2.enabled = false;
    processor->ApplyConfig(config);
    int init_result = processor->Initialize();
    if (init_result != webrtc::AudioProcessing::kNoError) {
      processor->Release();
      throw std::runtime_error("audio_processing_initialize_failed:" +
                               std::to_string(init_result));
    }
    return processor;
  }

  std::vector<int16_t> resample_render(const std::vector<int16_t>& raw, int sample_rate) {
    if (sample_rate == 24000) {
      return render_resampler_.process(raw);
    }
    return resample_linear(raw, sample_rate, kSampleRate);
  }

  std::vector<int16_t> resample_capture(const std::vector<int16_t>& raw, int sample_rate) {
    if (sample_rate == 24000) {
      return capture_resampler_.process(raw);
    }
    return resample_linear(raw, sample_rate, kSampleRate);
  }

 public:
  json capabilities() const {
    return {
        {"engine", "native_webrtc_apm"},
        {"internal_frame_ms", kFrameMs},
        {"aec_enabled", true},
        {"noise_suppression_enabled", true},
        {"automatic_gain_control_enabled", false},
        {"high_pass_filter_enabled", true},
        {"resampler", "polyphase_fir_2_3_45tap_blackman"},
        {"capabilities",
         {
             {"aec", true},
             {"noise_suppression", true},
             {"automatic_gain_control", false},
             {"high_pass_filter", true},
             {"anti_alias_resampler", true},
             {"frame_ms", kFrameMs},
         }},
    };
  }

  json observe_render(const std::vector<uint8_t>& pcm, int sample_rate) {
    std::vector<int16_t> input = resample_render(bytes_to_samples(pcm), sample_rate);
    webrtc::StreamConfig config(kSampleRate, 1);
    for (size_t offset = 0; offset < input.size(); offset += kFrameSamples) {
      std::vector<int16_t> frame = pad_frame(input, offset);
      std::vector<int16_t> output(kFrameSamples, 0);
      int result = apm_->ProcessReverseStream(frame.data(), config, config, output.data());
      if (result != webrtc::AudioProcessing::kNoError) {
        throw std::runtime_error("process_reverse_stream_failed:" + std::to_string(result));
      }
      render_frames_ += 1;
    }
    reference_ready_ = render_frames_ > 0;
    json payload = capabilities();
    payload["reference_ready"] = reference_ready_;
    payload["render_frames"] = render_frames_;
    payload["render_peak"] = peak(input);
    payload["render_rms"] = rms(input);
    return payload;
  }

  json process_capture(const std::vector<uint8_t>& pcm, int sample_rate) {
    std::vector<int16_t> input = resample_capture(bytes_to_samples(pcm), sample_rate);
    int capture_peak = peak(input);
    int capture_rms = rms(input);
    int frame_count = 0;
    for (size_t offset = 0; offset < input.size(); offset += kFrameSamples) {
      frame_count += 1;
    }
    capture_frames_ += frame_count;
    std::vector<int16_t> output;
    output.reserve(input.size() + kFrameSamples);
    webrtc::StreamConfig config(kSampleRate, 1);
    bool any_voice_detected = false;
    webrtc::AudioProcessingStats last_stats;
    for (size_t offset = 0; offset < input.size(); offset += kFrameSamples) {
      std::vector<int16_t> frame = pad_frame(input, offset);
      std::vector<int16_t> processed(kFrameSamples, 0);
      apm_->set_stream_delay_ms(stream_delay_ms_);
      int result = apm_->ProcessStream(frame.data(), config, config, processed.data());
      if (result < webrtc::AudioProcessing::kBadStreamParameterWarning) {
        throw std::runtime_error("process_stream_failed:" + std::to_string(result));
      }
      last_stats = apm_->GetStatistics(true);
      if (last_stats.voice_detected && *last_stats.voice_detected) {
        any_voice_detected = true;
      }
      output.insert(output.end(), processed.begin(), processed.end());
    }
    if (output.size() > input.size()) {
      output.resize(input.size());
    }
    int output_peak = peak(output);
    int output_rms = rms(output);
    double residual = capture_rms > 0 ? static_cast<double>(output_rms) / capture_rms : 0.0;
    json payload = capabilities();
    payload["reason"] = reference_ready_ ? "native_webrtc_apm"
                                         : "native_webrtc_apm_hpf_ns_vad_active";
    payload["output_audio_b64"] = base64_encode(samples_to_bytes(output));
    payload["reference_ready"] = reference_ready_;
    payload["render_frames"] = render_frames_;
    payload["capture_frames"] = capture_frames_;
    payload["capture_peak"] = capture_peak;
    payload["capture_rms"] = capture_rms;
    payload["output_peak"] = output_peak;
    payload["output_rms"] = output_rms;
    payload["residual_echo_ratio"] = residual;
    payload["echo_return_loss_enhancement_db"] =
        !reference_ready_
            ? 0.0
            : (last_stats.echo_return_loss_enhancement
                   ? *last_stats.echo_return_loss_enhancement
                   : erle_db(capture_rms, output_rms));
    payload["residual_echo_likelihood"] =
        (reference_ready_ && last_stats.residual_echo_likelihood)
            ? *last_stats.residual_echo_likelihood
            : 0.0;
    payload["delay_ms"] =
        last_stats.delay_ms ? *last_stats.delay_ms : stream_delay_ms_;
    payload["divergent_filter_fraction"] =
        last_stats.divergent_filter_fraction
            ? *last_stats.divergent_filter_fraction
            : 0.0;
    payload["voice_detected"] = any_voice_detected;
    payload["suppressed"] = reference_ready_ && capture_rms > 0 && output_rms < capture_rms * 0.25;
    return payload;
  }

  void reset(int stream_delay_ms = -1) {
    if (stream_delay_ms >= 0) {
      stream_delay_ms_ = std::clamp(stream_delay_ms, 0, 500);
    }
    if (apm_) {
      apm_->Initialize();
    }
    render_resampler_.reset();
    capture_resampler_.reset();
    reference_ready_ = false;
    render_frames_ = 0;
    capture_frames_ = 0;
  }

  int stream_delay_ms() const { return stream_delay_ms_; }

 private:
  webrtc::AudioProcessing* apm_ = nullptr;
  Polyphase24kTo16kResampler render_resampler_;
  Polyphase24kTo16kResampler capture_resampler_;
  int stream_delay_ms_ = 160;
  bool reference_ready_ = false;
  int render_frames_ = 0;
  int capture_frames_ = 0;
};

json response(const json& request, bool ok, json result = json::object(), const std::string& error = "") {
  json payload = {{"id", request.value("id", json(nullptr))}, {"ok", ok}};
  if (!result.is_null()) {
    payload["result"] = result;
  }
  if (!error.empty()) {
    payload["error"] = error;
  }
  return payload;
}

std::string arg_value(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return argv[i + 1];
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  std::string engine = arg_value(argc, argv, "--engine", "native_webrtc_apm");
  std::string profile = arg_value(argc, argv, "--profile", "doorbell_default");
  int stream_delay_ms = std::stoi(arg_value(argc, argv, "--stream-delay-ms", "160"));
  if (engine != "native_webrtc_apm") {
    json request = {{"id", nullptr}};
    std::cout << response(request, false, json::object(), "unsupported_engine:" + engine).dump()
              << std::endl;
    return 1;
  }

  std::unique_ptr<WebRtcApmWorker> worker;
  try {
    worker = std::make_unique<WebRtcApmWorker>(stream_delay_ms);
  } catch (const std::exception& exc) {
    json request = {{"id", nullptr}};
    std::cout << response(request, false, json::object(),
                          std::string("native_webrtc_apm_unavailable:") + exc.what())
              << std::endl;
    return 1;
  }

  std::string line;
  while (std::getline(std::cin, line)) {
    json request;
    try {
      request = json::parse(line);
      std::string type = request.value("type", "");
      if (type == "hello") {
        json result = worker->capabilities();
        result["profile"] = profile;
        result["reference_ready"] = false;
        std::cout << response(request, true, result).dump() << std::endl;
      } else if (type == "render") {
        auto audio = base64_decode(request.value("audio_b64", ""));
        int sample_rate = request.value("sample_rate", kSampleRate);
        json result = worker->observe_render(audio, sample_rate);
        result["profile"] = profile;
        std::cout << response(request, true, result).dump() << std::endl;
      } else if (type == "capture") {
        auto audio = base64_decode(request.value("audio_b64", ""));
        int sample_rate = request.value("sample_rate", kSampleRate);
        json result = worker->process_capture(audio, sample_rate);
        result["profile"] = profile;
        std::cout << response(request, true, result).dump() << std::endl;
      } else if (type == "reset") {
        int next_delay = -1;
        if (request.contains("stream_delay_ms")) {
          const auto& raw_delay = request["stream_delay_ms"];
          if (raw_delay.is_number_unsigned()) {
            uint64_t val = raw_delay.get<uint64_t>();
            next_delay = static_cast<int>(std::min<uint64_t>(val, 500));
          } else if (raw_delay.is_number_integer()) {
            int64_t val = raw_delay.get<int64_t>();
            next_delay = static_cast<int>(std::clamp<int64_t>(val, 0, 500));
          }
        }
        worker->reset(next_delay);
        std::cout << response(request, true,
                              {{"reset", true}, {"stream_delay_ms", worker->stream_delay_ms()}})
                         .dump()
                  << std::endl;
      } else if (type == "shutdown") {
        std::cout << response(request, true, {{"shutdown", true}}).dump() << std::endl;
        return 0;
      } else {
        std::cout << response(request, false, json::object(), "unknown_message_type:" + type).dump()
                  << std::endl;
      }
    } catch (const std::exception& exc) {
      if (request.is_null()) {
        request = {{"id", nullptr}};
      }
      std::cout << response(request, false, json::object(),
                            std::string("worker_exception:") + exc.what())
                << std::endl;
    }
  }
  return 0;
}
