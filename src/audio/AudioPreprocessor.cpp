#include "AudioPreprocessor.hpp"
#include <array>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Integrate dr_wav and dr_mp3
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"

#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"

#define DR_FLAC_IMPLEMENTATION
#include "dr_flac.h"

// Pre-computed slaney mel filterbank (matches Python WhisperFeatureExtractor)
#include "mel_fb_data.inc"

namespace {

// Convert Hz to mel scale
inline float hz_to_mel(float hz) {
    return 2595.0f * std::log10(1.0f + hz / 700.0f);
}

inline float mel_to_hz(float mel) {
    return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
}

std::vector<float> build_mel_filterbank(int n_mels, int n_fft, int sample_rate) {
    int n_freq = n_fft / 2 + 1;
    float mel_low = hz_to_mel(0.0f);
    float mel_high = hz_to_mel(static_cast<float>(sample_rate) / 2.0f);

    std::vector<float> mel_points(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        float mel = mel_low + (mel_high - mel_low) * i / (n_mels + 1);
        mel_points[i] = static_cast<float>(std::floor(0.5f + mel_to_hz(mel) * n_fft / sample_rate));
    }

    std::vector<float> filters(n_mels * n_freq, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        for (int f = 0; f < n_freq; ++f) {
            float f_start = mel_points[m];
            float f_center = mel_points[m + 1];
            float f_end = mel_points[m + 2];

            if (f >= f_start && f <= f_center && f_center > f_start) {
                filters[m * n_freq + f] = (f - f_start) / (f_center - f_start);
            } else if (f >= f_center && f <= f_end && f_end > f_center) {
                filters[m * n_freq + f] = (f_end - f) / (f_end - f_center);
            }
        }
    }
    return filters;
}

// Local loaders via dr_libs
bool load_wav_dr(const std::string& path, AudioBuffer& audio, std::string* error) {
    drwav wav;
    if (!drwav_init_file(&wav, path.c_str(), nullptr)) {
        if (error) *error = "Failed to init WAV file";
        return false;
    }

    audio.sample_rate = wav.sampleRate;
    audio.channels = wav.channels;
    audio.samples.resize(wav.totalPCMFrameCount * wav.channels);
    
    drwav_read_pcm_frames_f32(&wav, wav.totalPCMFrameCount, audio.samples.data());
    drwav_uninit(&wav);
    return true;
}

bool load_mp3_dr(const std::string& path, AudioBuffer& audio, std::string* error) {
    drmp3 mp3;
    if (!drmp3_init_file(&mp3, path.c_str(), nullptr)) {
        if (error) *error = "Failed to init MP3 file";
        return false;
    }

    audio.sample_rate = mp3.sampleRate;
    audio.channels = mp3.channels;
    
    drmp3_uint64 total_pcm_frames = drmp3_get_pcm_frame_count(&mp3);
    if (total_pcm_frames == 0) {
        std::vector<float> temp_buffer;
        std::vector<float> chunk(4096 * mp3.channels);
        while (true) {
            drmp3_uint64 read_frames = drmp3_read_pcm_frames_f32(&mp3, 4096, chunk.data());
            if (read_frames == 0) break;
            temp_buffer.insert(temp_buffer.end(), chunk.begin(), chunk.begin() + read_frames * mp3.channels);
        }
        audio.samples = std::move(temp_buffer);
    } else {
        audio.samples.resize(total_pcm_frames * mp3.channels);
        drmp3_read_pcm_frames_f32(&mp3, total_pcm_frames, audio.samples.data());
    }

    drmp3_uninit(&mp3);
    return true;
}

bool load_flac_dr(const std::string& path, AudioBuffer& audio, std::string* error) {
    drflac* flac = drflac_open_file(path.c_str(), nullptr);
    if (!flac) {
        if (error) *error = "Failed to open FLAC file";
        return false;
    }

    audio.sample_rate = flac->sampleRate;
    audio.channels = flac->channels;
    audio.samples.resize(flac->totalPCMFrameCount * flac->channels);

    drflac_read_pcm_frames_f32(flac, flac->totalPCMFrameCount, audio.samples.data());
    drflac_close(flac);
    return true;
}

// Subprocess pipe decoding via ffmpeg
bool load_via_ffmpeg(const std::string& path, AudioBuffer& audio, std::string* error) {
    std::string cmd = "ffmpeg -v error -i \"" + path + "\" -f s16le -ac 1 -ar 16000 -";
#ifdef _WIN32
    FILE* pipe = _popen(cmd.c_str(), "rb");
#else
    FILE* pipe = popen(cmd.c_str(), "r");
#endif

    if (!pipe) {
        if (error) *error = "Failed to open ffmpeg pipe";
        return false;
    }

    std::vector<float> samples;
    int16_t buffer[4096];
    size_t count;
    while ((count = fread(buffer, sizeof(int16_t), 4096, pipe)) > 0) {
        for (size_t i = 0; i < count; ++i) {
            samples.push_back(static_cast<float>(buffer[i]) / 32768.0f);
        }
    }

#ifdef _WIN32
    int exit_code = _pclose(pipe);
#else
    int exit_code = pclose(pipe);
#endif

    if (exit_code != 0 || samples.empty()) {
        if (error) *error = "ffmpeg failed or executable not found (exit code: " + std::to_string(exit_code) + ")";
        return false;
    }

    audio.sample_rate = 16000;
    audio.channels = 1;
    audio.samples = std::move(samples);
    return true;
}

bool load_wav_from_memory_dr(const uint8_t* data, size_t size, AudioBuffer& audio, std::string* error) {
    drwav wav;
    if (!drwav_init_memory(&wav, data, size, nullptr)) {
        if (error) *error = "Failed to init WAV memory data";
        return false;
    }
    audio.sample_rate = wav.sampleRate;
    audio.channels = wav.channels;
    audio.samples.resize(wav.totalPCMFrameCount * wav.channels);
    drwav_read_pcm_frames_f32(&wav, wav.totalPCMFrameCount, audio.samples.data());
    drwav_uninit(&wav);
    return true;
}

bool load_mp3_from_memory_dr(const uint8_t* data, size_t size, AudioBuffer& audio, std::string* error) {
    drmp3 mp3;
    if (!drmp3_init_memory(&mp3, data, size, nullptr)) {
        if (error) *error = "Failed to init MP3 memory data";
        return false;
    }
    audio.sample_rate = mp3.sampleRate;
    audio.channels = mp3.channels;
    drmp3_uint64 total_pcm_frames = drmp3_get_pcm_frame_count(&mp3);
    if (total_pcm_frames == 0) {
        std::vector<float> temp_buffer;
        std::vector<float> chunk(4096 * mp3.channels);
        while (true) {
            drmp3_uint64 read_frames = drmp3_read_pcm_frames_f32(&mp3, 4096, chunk.data());
            if (read_frames == 0) break;
            temp_buffer.insert(temp_buffer.end(), chunk.begin(), chunk.begin() + read_frames * mp3.channels);
        }
        audio.samples = std::move(temp_buffer);
    } else {
        audio.samples.resize(total_pcm_frames * mp3.channels);
        drmp3_read_pcm_frames_f32(&mp3, total_pcm_frames, audio.samples.data());
    }
    drmp3_uninit(&mp3);
    return true;
}

bool load_flac_from_memory_dr(const uint8_t* data, size_t size, AudioBuffer& audio, std::string* error) {
    drflac* flac = drflac_open_memory(data, size, nullptr);
    if (!flac) {
        if (error) *error = "Failed to open FLAC memory data";
        return false;
    }
    audio.sample_rate = flac->sampleRate;
    audio.channels = flac->channels;
    audio.samples.resize(flac->totalPCMFrameCount * flac->channels);
    drflac_read_pcm_frames_f32(flac, flac->totalPCMFrameCount, audio.samples.data());
    drflac_close(flac);
    return true;
}

constexpr int kWhisperNFft = 400;
constexpr int kWhisperHalfFft = kWhisperNFft / 2;   // 200
constexpr int kWhisperNFreq = kWhisperNFft / 2 + 1; // 201

struct ComplexF32 {
    float re;
    float im;
};

struct Fft400Tables {
    // Periodic Hann window (matches PyTorch hann_window(400, periodic=True))
    std::array<float, kWhisperNFft> hann{};
    // Stage 1 twiddles for 200 = 8 * 5 * 5 FFT: W_200^(k3 * p), k3 in [1, 4], p in [0, 39]
    std::array<std::array<ComplexF32, 40>, 4> twiddle_s1{};
    // Stage 2 twiddles: W_40^(k2 * m1), k2 in [1, 4], m1 in [0, 7]
    std::array<std::array<ComplexF32, 8>, 4> twiddle_s2{};
    // Real-to-complex unpack twiddles: W_400^k, k in [0, 99] (k = 1..99 used)
    std::array<ComplexF32, 100> twiddle_rfft{};

    Fft400Tables() {
        for (int n = 0; n < kWhisperNFft; ++n) {
            hann[n] = static_cast<float>(
                0.5 * (1.0 - std::cos(2.0 * M_PI * n / kWhisperNFft)));
        }
        for (int k3 = 1; k3 <= 4; ++k3) {
            for (int p = 0; p < 40; ++p) {
                const double angle = -2.0 * M_PI * (k3 * p) / static_cast<double>(kWhisperHalfFft);
                twiddle_s1[k3 - 1][p] = {
                    static_cast<float>(std::cos(angle)),
                    static_cast<float>(std::sin(angle))
                };
            }
        }
        for (int k2 = 1; k2 <= 4; ++k2) {
            for (int m1 = 0; m1 < 8; ++m1) {
                const double angle = -2.0 * M_PI * (k2 * m1) / 40.0;
                twiddle_s2[k2 - 1][m1] = {
                    static_cast<float>(std::cos(angle)),
                    static_cast<float>(std::sin(angle))
                };
            }
        }
        for (int k = 0; k < 100; ++k) {
            const double angle = -2.0 * M_PI * k / static_cast<double>(kWhisperNFft);
            twiddle_rfft[k] = {
                static_cast<float>(std::cos(angle)),
                static_cast<float>(std::sin(angle))
            };
        }
    }
};

const Fft400Tables& get_fft400_tables() {
    static const Fft400Tables tables;
    return tables;
}

inline ComplexF32 cmul(ComplexF32 a, ComplexF32 b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

inline void radix5_forward(
    ComplexF32 x0, ComplexF32 x1, ComplexF32 x2, ComplexF32 x3, ComplexF32 x4,
    ComplexF32& y0, ComplexF32& y1, ComplexF32& y2, ComplexF32& y3, ComplexF32& y4) {
    constexpr float kC1 =  0.30901699437494742410f; // cos(2*pi/5)
    constexpr float kC2 = -0.80901699437494742410f; // cos(4*pi/5)
    constexpr float kS1 =  0.95105651629515357212f; // sin(2*pi/5)
    constexpr float kS2 =  0.58778525229247312917f; // sin(4*pi/5)

    const float t1_re = x1.re + x4.re;
    const float t1_im = x1.im + x4.im;
    const float t2_re = x2.re + x3.re;
    const float t2_im = x2.im + x3.im;
    const float t3_re = x1.re - x4.re;
    const float t3_im = x1.im - x4.im;
    const float t4_re = x2.re - x3.re;
    const float t4_im = x2.im - x3.im;

    y0 = {x0.re + t1_re + t2_re, x0.im + t1_im + t2_im};

    const float r1_re = x0.re + kC1 * t1_re + kC2 * t2_re;
    const float r1_im = x0.im + kC1 * t1_im + kC2 * t2_im;
    const float i1_re = kS1 * t3_re + kS2 * t4_re;
    const float i1_im = kS1 * t3_im + kS2 * t4_im;

    y1 = {r1_re + i1_im, r1_im - i1_re};
    y4 = {r1_re - i1_im, r1_im + i1_re};

    const float r2_re = x0.re + kC2 * t1_re + kC1 * t2_re;
    const float r2_im = x0.im + kC2 * t1_im + kC1 * t2_im;
    const float i2_re = kS2 * t3_re - kS1 * t4_re;
    const float i2_im = kS2 * t3_im - kS1 * t4_im;

    y2 = {r2_re + i2_im, r2_im - i2_re};
    y3 = {r2_re - i2_im, r2_im + i2_re};
}

inline void radix8_forward(const ComplexF32 x[8], ComplexF32 y[8]) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f; // sqrt(2)/2

    const ComplexF32 a0 = {x[0].re + x[4].re, x[0].im + x[4].im};
    const ComplexF32 a1 = {x[0].re - x[4].re, x[0].im - x[4].im};
    const ComplexF32 a2 = {x[2].re + x[6].re, x[2].im + x[6].im};
    const ComplexF32 a3 = {x[2].re - x[6].re, x[2].im - x[6].im};

    const ComplexF32 e0 = {a0.re + a2.re, a0.im + a2.im};
    const ComplexF32 e2 = {a0.re - a2.re, a0.im - a2.im};
    const ComplexF32 e1 = {a1.re + a3.im, a1.im - a3.re};
    const ComplexF32 e3 = {a1.re - a3.im, a1.im + a3.re};

    const ComplexF32 b0 = {x[1].re + x[5].re, x[1].im + x[5].im};
    const ComplexF32 b1 = {x[1].re - x[5].re, x[1].im - x[5].im};
    const ComplexF32 b2 = {x[3].re + x[7].re, x[3].im + x[7].im};
    const ComplexF32 b3 = {x[3].re - x[7].re, x[3].im - x[7].im};

    const ComplexF32 o0 = {b0.re + b2.re, b0.im + b2.im};
    const ComplexF32 o2 = {b0.re - b2.re, b0.im - b2.im};
    const ComplexF32 o1 = {b1.re + b3.im, b1.im - b3.re};
    const ComplexF32 o3 = {b1.re - b3.im, b1.im + b3.re};

    y[0] = {e0.re + o0.re, e0.im + o0.im};
    y[4] = {e0.re - o0.re, e0.im - o0.im};

    const ComplexF32 t1 = {
        kInvSqrt2 * (o1.re + o1.im),
        kInvSqrt2 * (o1.im - o1.re)
    };
    y[1] = {e1.re + t1.re, e1.im + t1.im};
    y[5] = {e1.re - t1.re, e1.im - t1.im};

    const ComplexF32 t2 = {o2.im, -o2.re};
    y[2] = {e2.re + t2.re, e2.im + t2.im};
    y[6] = {e2.re - t2.re, e2.im - t2.im};

    const ComplexF32 t3 = {
        kInvSqrt2 * (o3.im - o3.re),
        kInvSqrt2 * (-o3.re - o3.im)
    };
    y[3] = {e3.re + t3.re, e3.im + t3.im};
    y[7] = {e3.re - t3.re, e3.im - t3.im};
}

// Self-contained 400-point real-to-complex FFT using even/odd packing into a
// 200-point mixed-radix (8 * 5 * 5) complex FFT, outputting power_spec[0..200].
void rfft400_power_spectrum(const float frame[kWhisperNFft],
                            float power_spec[kWhisperNFreq],
                            const Fft400Tables& tables) {
    ComplexF32 z[kWhisperHalfFft];
    for (int m = 0; m < kWhisperHalfFft; ++m) {
        z[m] = {frame[2 * m], frame[2 * m + 1]};
    }

    // Stage 1: 40 radix-5 DFTs along m3 in [0, 4], with W_200^(k3 * p) twiddles.
    ComplexF32 stage1[kWhisperHalfFft];
    for (int p = 0; p < 40; ++p) {
        ComplexF32 y0, y1, y2, y3, y4;
        radix5_forward(
            z[p], z[p + 40], z[p + 80], z[p + 120], z[p + 160],
            y0, y1, y2, y3, y4);
        const int base = p * 5;
        stage1[base]     = y0;
        stage1[base + 1] = cmul(y1, tables.twiddle_s1[0][p]);
        stage1[base + 2] = cmul(y2, tables.twiddle_s1[1][p]);
        stage1[base + 3] = cmul(y3, tables.twiddle_s1[2][p]);
        stage1[base + 4] = cmul(y4, tables.twiddle_s1[3][p]);
    }

    // Stage 2: 40 radix-5 DFTs along m2 in [0, 4], with W_40^(k2 * m1) twiddles.
    // Stored as stage2[(k3 + 5 * k2) * 8 + m1] so Stage 3 reads contiguous 8-element blocks.
    ComplexF32 stage2[kWhisperHalfFft];
    for (int m1 = 0; m1 < 8; ++m1) {
        for (int k3 = 0; k3 < 5; ++k3) {
            ComplexF32 y0, y1, y2, y3, y4;
            radix5_forward(
                stage1[(m1 +  0) * 5 + k3],
                stage1[(m1 +  8) * 5 + k3],
                stage1[(m1 + 16) * 5 + k3],
                stage1[(m1 + 24) * 5 + k3],
                stage1[(m1 + 32) * 5 + k3],
                y0, y1, y2, y3, y4);
            stage2[(k3 +  0) * 8 + m1] = y0;
            stage2[(k3 +  5) * 8 + m1] = cmul(y1, tables.twiddle_s2[0][m1]);
            stage2[(k3 + 10) * 8 + m1] = cmul(y2, tables.twiddle_s2[1][m1]);
            stage2[(k3 + 15) * 8 + m1] = cmul(y3, tables.twiddle_s2[2][m1]);
            stage2[(k3 + 20) * 8 + m1] = cmul(y4, tables.twiddle_s2[3][m1]);
        }
    }

    // Stage 3: 25 radix-8 DFTs along m1 in [0, 7] -> Z[r + 25 * k1].
    for (int r = 0; r < 25; ++r) {
        ComplexF32 y8[8];
        radix8_forward(&stage2[r * 8], y8);
        for (int k1 = 0; k1 < 8; ++k1) {
            z[r + 25 * k1] = y8[k1];
        }
    }

    // Unpack 200-point complex DFT Z[0..199] into 201 real-FFT power bins.
    const float dc = z[0].re + z[0].im;
    const float nyq = z[0].re - z[0].im;
    power_spec[0] = dc * dc;
    power_spec[kWhisperHalfFft] = nyq * nyq;
    power_spec[100] = z[100].re * z[100].re + z[100].im * z[100].im;

    for (int k = 1; k < 100; ++k) {
        const ComplexF32 zk = z[k];
        const ComplexF32 zmk = z[kWhisperHalfFft - k];
        const ComplexF32 ek = {0.5f * (zk.re + zmk.re), 0.5f * (zk.im - zmk.im)};
        const ComplexF32 ok = {0.5f * (zk.im + zmk.im), 0.5f * (zmk.re - zk.re)};
        const ComplexF32 t = cmul(tables.twiddle_rfft[k], ok);

        const float xk_re = ek.re + t.re;
        const float xk_im = ek.im + t.im;
        power_spec[k] = xk_re * xk_re + xk_im * xk_im;

        const float xmk_re = ek.re - t.re;
        const float xmk_im = ek.im - t.im;
        power_spec[kWhisperHalfFft - k] = xmk_re * xmk_re + xmk_im * xmk_im;
    }
}

} // anonymous namespace

// ============================================================
// load_audio
// ============================================================

bool load_audio(const std::string& path, AudioBuffer& audio, std::string* error) {
    std::string ext = "";
    size_t idx = path.find_last_of('.');
    if (idx != std::string::npos) {
        ext = path.substr(idx + 1);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    std::string local_error = "";
    if (ext == "mp3") {
        if (load_mp3_dr(path, audio, &local_error)) return true;
    } else if (ext == "wav") {
        if (load_wav_dr(path, audio, &local_error)) return true;
    } else if (ext == "flac") {
        if (load_flac_dr(path, audio, &local_error)) return true;
    }

    // Attempt native format trial if unknown ext
    if (ext != "mp3" && ext != "wav" && ext != "flac") {
        if (load_wav_dr(path, audio, nullptr)) return true;
        if (load_mp3_dr(path, audio, nullptr)) return true;
        if (load_flac_dr(path, audio, nullptr)) return true;
    }

    // Fallback to FFmpeg pipe
    std::string ffmpeg_error = "";
    if (load_via_ffmpeg(path, audio, &ffmpeg_error)) {
        return true;
    }

    if (error) {
        *error = "Local decode failed (" + local_error + ") and FFmpeg fallback failed (" + ffmpeg_error + ")";
    }
    return false;
}

// ============================================================
// load_audio_from_memory
// ============================================================

bool load_audio_from_memory(const uint8_t* data, size_t size, const std::string& format, AudioBuffer& audio, std::string* error) {
    if (!data || size == 0) {
        if (error) *error = "Memory data is empty";
        return false;
    }

    std::string fmt = format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);

    std::string local_error = "";
    if (fmt == "mp3") {
        if (load_mp3_from_memory_dr(data, size, audio, &local_error)) return true;
    } else if (fmt == "wav") {
        if (load_wav_from_memory_dr(data, size, audio, &local_error)) return true;
    } else if (fmt == "flac") {
        if (load_flac_from_memory_dr(data, size, audio, &local_error)) return true;
    }

    // fallback try all if specific failed or fmt is unknown
    if (load_wav_from_memory_dr(data, size, audio, nullptr)) return true;
    if (load_mp3_from_memory_dr(data, size, audio, nullptr)) return true;
    if (load_flac_from_memory_dr(data, size, audio, nullptr)) return true;

    if (error) {
        *error = "Failed to decode audio memory data (" + local_error + ")";
    }
    return false;
}

// ============================================================
// load_wav (Compatibility wrapper)
// ============================================================

bool load_wav(const std::string& path, WavFile& wav, std::string* error) {
    return load_audio(path, wav, error);
}

// ============================================================
// High-quality Resampler powered by libsoxr (100% parity with librosa/soxr)
// ============================================================

#include "soxr.h"

void resample_audio(const std::vector<float>& input, int src_rate, int dst_rate, std::vector<float>& output) {
    if (input.empty()) {
        output.clear();
        return;
    }
    if (src_rate <= 0 || dst_rate <= 0 || src_rate == dst_rate) {
        output = input;
        return;
    }

    size_t target_len = static_cast<size_t>(std::ceil(static_cast<double>(input.size()) * dst_rate / src_rate));
    output.resize(target_len + 256);

    size_t idone = 0;
    size_t odone = 0;

    soxr_io_spec_t io_spec = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
    soxr_quality_spec_t q_spec = soxr_quality_spec(SOXR_HQ, 0);

    soxr_error_t err = soxr_oneshot(
        static_cast<double>(src_rate),
        static_cast<double>(dst_rate),
        1,
        input.data(),
        input.size(),
        &idone,
        output.data(),
        output.size(),
        &odone,
        &io_spec,
        &q_spec,
        nullptr
    );

    if (err) {
        output = input;
        return;
    }

    output.resize(odone);
}

void resample_to_16k(const std::vector<float>& input, int src_rate, std::vector<float>& output) {
    resample_audio(input, src_rate, 16000, output);
}

void resample_to_24k(const std::vector<float>& input, int src_rate, std::vector<float>& output) {
    resample_audio(input, src_rate, 24000, output);
}

// ============================================================
// compute_mel_spectrogram
// ============================================================

bool compute_mel_spectrogram(const std::vector<float>& samples_16k,
                             MelSpectrogram& mel,
                             std::string* error) {
    const int n_fft = kWhisperNFft;
    const int hop_length = 160;
    const int n_mels = 128;
    const int n_freq = kWhisperNFreq;  // 201
    const size_t n_samples = samples_16k.size();
    if (n_samples == 0) {
        if (error) *error = "Input samples vector is empty";
        return false;
    }

    // 动态计算帧数。在 PyTorch（center=True）中，帧数为 n_samples / hop_length + 1
    int n_frames = static_cast<int>(n_samples / hop_length + 1);
    int actual_frames = n_frames;

    // Precomputed periodic Hann window and 400-point FFT twiddle tables (thread-safe static const)
    const Fft400Tables& fft_tables = get_fft400_tables();

    // Mel filterbank: kMelFbData from embedded inc file (201 freqs x 128 mels)

    // Compute mel spectrogram
    float windowed_frame[kWhisperNFft];
    float power_spec[kWhisperNFreq];
    std::vector<float> mel_full(static_cast<size_t>(n_mels) * n_frames);
    // Reflect padding: mirrors PyTorch F.pad mode='reflect'
    // Left:  idx < 0        → signal[-idx]     (idx=-200→200, idx=-1→1)
    // Valid: 0 <= idx < N   → signal[idx]
    // Right: idx >= N       → signal[2N-idx-2]  (idx=N→N-2, idx=N+1→N-3,...)
    auto reflect_idx = [&](int idx) -> int {
        if (idx < 0) return -idx;
        if (idx >= static_cast<int>(n_samples)) {
            int over = idx - static_cast<int>(n_samples);
            return static_cast<int>(n_samples) - over - 2;
        }
        return idx;
    };

    for (int frm = 0; frm < n_frames; ++frm) {
        // With center=True, frame center is at frm * hop
        int center = frm * hop_length;
        int start = center - n_fft / 2;

        for (int n = 0; n < n_fft; ++n) {
            int idx = reflect_idx(start + n);
            // 边界保护：以防反射后仍然越界（在极其短的音频上可能出现）
            if (idx < 0) idx = 0;
            else if (idx >= static_cast<int>(n_samples)) idx = static_cast<int>(n_samples) - 1;

            windowed_frame[n] = samples_16k[idx] * fft_tables.hann[n];
        }

        rfft400_power_spectrum(windowed_frame, power_spec, fft_tables);

        for (int m = 0; m < n_mels; ++m) {
            float mel_energy = 0.0f;
            // kMelFbData is (201, 128) = (freq, mel), indexed [f * kMelFbMels + m]
            for (int f = 0; f < n_freq; ++f)
                mel_energy += power_spec[f] * kMelFbData[f * kMelFbMels + m];
            mel_energy = std::max(mel_energy, 1e-10f);
            mel_full[static_cast<size_t>(frm) * n_mels + m] = std::log10(mel_energy);
        }
    }

    // Whisper normalization: clamp to [max-8, max], then scale
    {
        float mel_max = -1e30f;
        for (size_t i = 0; i < mel_full.size(); ++i)
            mel_max = std::max(mel_max, mel_full[i]);
        float mel_min = mel_max - 8.0f;
        for (size_t i = 0; i < mel_full.size(); ++i) {
            mel_full[i] = std::max(mel_full[i], mel_min);
            mel_full[i] = (mel_full[i] + 4.0f) / 4.0f;
        }
    }

    mel.n_frames = n_frames;
    mel.n_mels = n_mels;
    mel.actual_frames = actual_frames;
    mel.data = std::move(mel_full);

    return true;
}

bool save_wav(const std::string& path, const std::vector<float>& samples, unsigned int sample_rate) {
    if (samples.empty()) return false;
    drwav wav;
    drwav_data_format format;
    format.container = drwav_container_riff;
    format.format = DR_WAVE_FORMAT_IEEE_FLOAT;
    format.channels = 1;
    format.sampleRate = sample_rate;
    format.bitsPerSample = 32;

    if (!drwav_init_file_write(&wav, path.c_str(), &format, nullptr)) {
        return false;
    }

    drwav_uint64 frames_written = drwav_write_pcm_frames(&wav, samples.size(), samples.data());
    drwav_uninit(&wav);
    return frames_written == samples.size();
}
