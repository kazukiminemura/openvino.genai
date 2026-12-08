"""Export Qwen3 PHOTON to OpenVINO and generate a single chat completion."""

import argparse
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops
from openvino._offline_transformations import apply_make_stateful_transformation
from transformers import AutoTokenizer


REPO = "SegmentfaultAI/Qwen3-1.7B-PHOTON"
REVISION = "491fd8bd9e20a671c0ab69c0f6d33c6f369620a9"


def with_token_history(graph):
    # GenAI sends the prompt once and one new ID on each subsequent step.
    # Keep IDs on sequence axis 2 so GenAI can reset or trim the prefix.
    ids = ops.parameter([1, -1], np.int64, name="input_ids")
    mask = ops.parameter([1, -1], np.int64, name="attention_mask")
    beam = ops.parameter([1], np.int32, name="beam_idx")
    past = ops.parameter([1, 1, -1, 1], np.int64, name="past_ids")
    history = ops.squeeze(ops.gather(past, beam, 0), [1, 3])
    prefix = ops.concat([history, ids], 1)
    active = ops.squeeze(ops.non_zero(ops.squeeze(mask, [0])), [0])
    visible = ops.gather(prefix, active, 1)
    graph.input(0).replace(visible.output(0))
    present = ops.result(ops.unsqueeze(prefix, [1, 3]))
    logits = graph.get_results()[0]
    logits.output(0).set_names({"logits"})
    model = ov.Model([logits, present], [ids, mask, beam, past], "Qwen3-PHOTON")
    apply_make_stateful_transformation(model, [(past, present)])
    return model


def export(directory):
    import torch
    from openvino_tokenizers import convert_tokenizer
    from transformers import AutoModelForCausalLM

    class PhotonLogits(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids):
            embeddings = self.model.get_input_embeddings()(input_ids)
            hidden, _ = self.model._hierarchy(embeddings, reconstruct=False)
            return self.model.get_output_embeddings()(hidden[:, -1:])

    model = AutoModelForCausalLM.from_pretrained(
        REPO,
        revision=REVISION,
        trust_remote_code=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    with torch.inference_mode():
        graph = ov.convert_model(
            PhotonLogits(model).eval(),
            example_input=torch.ones((1, 19), dtype=torch.long),
            input=[ov.PartialShape([1, -1])],
        )
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    tokenizer.save_pretrained(directory)
    encoder, decoder = convert_tokenizer(tokenizer, with_detokenizer=True)
    ov.save_model(encoder, directory / "openvino_tokenizer.xml")
    ov.save_model(decoder, directory / "openvino_detokenizer.xml")
    model.config.save_pretrained(directory)
    model.generation_config.save_pretrained(directory)
    ov.save_model(with_token_history(graph), directory / "openvino_model.xml")


def chat_tokens(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def recursive_generate(prompt, limit, device):
    import torch
    from transformers import AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    model = (
        AutoModelForCausalLM.from_pretrained(
            REPO,
            revision=REVISION,
            trust_remote_code=True,
            dtype="auto",
        )
        .eval()
        .to(device)
    )
    inputs = torch.tensor([chat_tokens(tokenizer, prompt)], device=device)
    with torch.inference_mode():
        result = model.generate(inputs, recursive=True, max_new_tokens=limit)
    return tokenizer.decode(result[0, inputs.shape[1] :], skip_special_tokens=True)


def generate(directory, prompt, limit, device):
    import openvino_genai

    if limit == 0:
        return ""
    pipe = openvino_genai.LLMPipeline(str(directory), device, ATTENTION_BACKEND="SDPA")
    formatted = pipe.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        extra_context={"enable_thinking": False},
    )
    return pipe.generate(formatted, apply_chat_template=False, max_new_tokens=limit, do_sample=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    prepare = tasks.add_parser("export")
    prepare.add_argument("directory", type=Path)
    run = tasks.add_parser("generate")
    run.add_argument("directory", type=Path)
    run.add_argument("--device", default="CPU")
    native = tasks.add_parser("recursive", help="Use the checkpoint's PyTorch RecGen decoder")
    native.add_argument("--device", default="cpu")
    for command in (run, native):
        command.add_argument("prompt")
        command.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.task == "export":
        export(args.directory)
    else:
        if args.max_new_tokens < 0:
            parser.error("--max-new-tokens must be nonnegative")
        if args.task == "recursive":
            print(recursive_generate(args.prompt, args.max_new_tokens, args.device))
        else:
            print(generate(args.directory, args.prompt, args.max_new_tokens, args.device))


if __name__ == "__main__":
    main()
