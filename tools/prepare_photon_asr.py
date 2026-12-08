# SPDX-License-Identifier: Apache-2.0
"""Add the tokenizer and constants IRs needed to load an exported Photon model in GenAI."""

import argparse
import json
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops
from openvino_tokenizers import convert_tokenizer
from transformers import PreTrainedTokenizerFast


def feature_graph(window: np.ndarray, mel: np.ndarray) -> ov.Model:
    frames = ops.parameter([-1, len(window)], np.float32, name="frames")
    spectrum = ops.rdft(ops.multiply(frames, window), [1])
    magnitude = ops.sqrt(ops.reduce_sum(ops.multiply(spectrum, spectrum), [2], False))
    power = ops.power(magnitude, np.float32(2))
    filtered = ops.matmul(ops.constant(mel.T.copy()), power, False, True)
    log_mel = ops.divide(ops.log(ops.maximum(filtered, np.float32(1e-10))), np.float32(np.log(10)))
    floor = ops.subtract(ops.reduce_max(log_mel, [0, 1], False), np.float32(8))
    normalized = ops.divide(ops.add(ops.maximum(log_mel, floor), np.float32(4)), np.float32(4))
    return ov.Model([normalized], [frames], "photon_log_mel")


def prepare(model_dir: Path) -> None:
    model = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    if model.get("format") != 1:
        raise ValueError("Expected an AcousticPhotonASR format-1 OpenVINO IR directory")

    config_path = model_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") != "acoustic_photon_asr":
            raise ValueError(f"{config_path} belongs to another model")

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))
    tokenizer.eos_token = tokenizer.convert_ids_to_tokens(model["eos"][0])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer_ir, detokenizer_ir = convert_tokenizer(tokenizer, with_detokenizer=True)
    ov.save_model(tokenizer_ir, model_dir / "openvino_tokenizer.xml", compress_to_fp16=False)
    ov.save_model(detokenizer_ir, model_dir / "openvino_detokenizer.xml", compress_to_fp16=False)

    with np.load(model_dir / "constants.npz", allow_pickle=False) as data:
        constants = ov.Model([ops.constant(data["start"]), ops.constant(data["gain"])], [], "photon_constants")
        bands = data["mel"].shape[1]
        features = feature_graph(data["window"], data["mel"])
    ov.save_model(features, model_dir / "photon_features.xml", compress_to_fp16=False)
    ov.save_model(constants, model_dir / "photon_constants.xml", compress_to_fp16=False)

    config = {"model_type": "acoustic_photon_asr", "photon_mel_bands": bands}
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Existing Photon OpenVINO IR directory")
    prepare(parser.parse_args().model_dir)
