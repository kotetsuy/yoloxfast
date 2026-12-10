# SPDX-License-Identifier: Apache-2.0
"""Prepare YOLOX-Tiny QDQ models and compile Ryzen AI EP contexts."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np

from npu_common import no_overwrite
from yolox_tiny import INPUT_SHAPE, preprocess, read_image


class CalibrationTensors:
    def __init__(self, manifest):
        data = json.loads(manifest.read_text())
        self.input_name = data['input']
        self.paths = [manifest.parent / sample['tensor'] for sample in data['samples']]
        if not self.paths:
            raise ValueError('Empty calibration manifest')
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.paths)

    def get_next(self):
        path = next(self.iterator, None)
        if path is None:
            return None
        tensor = np.load(path, allow_pickle=False)
        if tensor.shape != INPUT_SHAPE or tensor.dtype != np.float32:
            raise ValueError(f'Invalid calibration tensor: {path}')
        return {self.input_name: tensor}


def quantize(args):
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import A8W8_CONFIG, A16W8_CONFIG

    presets = {'a8w8': A8W8_CONFIG, 'a16w8': A16W8_CONFIG}
    config = Config(global_quant_config=copy.deepcopy(presets[args.precision]))
    ModelQuantizer(config).quantize_model(str(args.model), str(args.output),
                                          CalibrationTensors(args.calibration))


def compile_context(args):
    import onnx
    import onnxruntime as ort

    provider = 'VitisAIExecutionProvider'
    if provider not in ort.get_available_providers():
        raise RuntimeError('Ryzen AI ONNX Runtime is required')
    options = ort.SessionOptions()
    options.log_severity_level = 1
    options.add_session_config_entry('ep.context_enable', '1')
    options.add_session_config_entry('ep.context_embed_mode', '1')
    options.add_session_config_entry('ep.context_file_path', str(args.output.resolve()))
    ep_options = {'enable_cache_file_io_in_mem': '0',
                  'cache_dir': str(args.output.resolve().parent / 'cache'),
                  'cache_key': args.output.stem}
    if args.config:
        ep_options['config_file'] = str(args.config.resolve())
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=[(provider, ep_options)])
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError('Vitis AI provider failed to initialize')
    tensor, _ = preprocess(read_image(args.image))
    session.run(None, {session.get_inputs()[0].name: tensor})
    context = onnx.load(args.output, load_external_data=False)
    if not any(node.op_type == 'EPContext' for node in context.graph.node):
        raise RuntimeError(f'No EPContext nodes in {args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    quant = commands.add_parser('quantize')
    quant.add_argument('--precision', choices=('a8w8', 'a16w8'), required=True)
    quant.add_argument('--calibration', type=Path, required=True)
    compile_cmd = commands.add_parser('compile')
    compile_cmd.add_argument('--image', type=Path, required=True)
    compile_cmd.add_argument('--config', type=Path)
    for command in (quant, compile_cmd):
        command.add_argument('--model', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # The SDK writes compiler diagnostics relative to the current directory.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    no_overwrite(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output.parent)
    operation = quantize if args.command == 'quantize' else compile_context
    operation(args)


if __name__ == '__main__':
    main()
