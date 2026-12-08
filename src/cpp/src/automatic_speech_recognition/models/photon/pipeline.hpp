// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "automatic_speech_recognition/pipeline_base.hpp"

namespace ov::genai {

std::unique_ptr<ASRPipelineImplBase> create_photon_asr_pipeline(const std::filesystem::path& models_path,
                                                                const std::string& device,
                                                                const ov::AnyMap& properties);

}  // namespace ov::genai
