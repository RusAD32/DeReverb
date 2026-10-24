#!/usr/bin/env python3
"""Compare unchanged FP32 UVR waveform execution, including total CPU time."""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def timed(call, repeats):
    call()
    walls, cpus = [], []
    for _ in range(repeats):
        wall, cpu = time.perf_counter(), time.process_time()
        result = call()
        walls.append(time.perf_counter() - wall)
        cpus.append(time.process_time() - cpu)
        assert np.isfinite(result).all()
    return {'wall_seconds': statistics.median(walls),
            'cpu_seconds': statistics.median(cpus),
            'wall_runs': walls, 'cpu_runs': cpus}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, default=ROOT/'validation-output/uvr-runtime.json')
    args = parser.parse_args()
    ort.disable_telemetry_events()
    path = ROOT/'Models/uvr_dereverb_44100_wave.onnx'
    inputs = {'wave': np.random.default_rng(41).normal(0,.05,(1,97344)).astype('f'),
              'crop': np.array([112], np.int64)}
    rows = []
    expected = {}
    for threads in (1, 2, 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        options.add_session_config_entry('session.inter_op.allow_spinning','0')
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        row = timed(lambda: session.run(None, inputs)[0], args.repeats)
        row.update(runtime='ONNX Runtime', threads=threads)
        rows.append(row)
        if threads == 1:
            for crop in (112,64):
                expected[crop] = session.run(None, {**inputs,'crop':np.array([crop],np.int64)})[0]
        print(json.dumps(row), flush=True)
        del session
    import openvino as ov
    core = ov.Core()
    # Keep the Fourier/filterbank graphs on ORT; OpenVINO only runs the CNN.
    dsp_options=ort.SessionOptions();dsp_options.intra_op_num_threads=1;dsp_options.inter_op_num_threads=1
    dsp_options.add_session_config_entry('session.intra_op.allow_spinning','0')
    dsp_options.add_session_config_entry('session.inter_op.allow_spinning','0')
    analysis=ort.InferenceSession(str(ROOT/'Models/uvr_analysis.onnx'),dsp_options)
    synthesis=ort.InferenceSession(str(ROOT/'Models/uvr_synthesis.onnx'),dsp_options)
    model = core.read_model(str(ROOT/'Models/uvr_mask.onnx'))
    for threads in (1,2,4):
        compiled = core.compile_model(model, 'CPU', {'PERFORMANCE_HINT':'LATENCY',
            'NUM_STREAMS':1, 'INFERENCE_NUM_THREADS':threads, 'INFERENCE_PRECISION_HINT':'f32', 'ENABLE_CPU_PINNING':False})
        request = compiled.create_infer_request()
        def infer(values=inputs):
            features,*specs=analysis.run(None,{'wave':values['wave']})
            mask=next(iter(request.infer({'features':features}).values()))
            return synthesis.run(None,{'crop':values['crop'],'mask':mask,
                **{f'spec{i}':spec for i,spec in enumerate(specs)}})[0]
        row = timed(infer, args.repeats)
        row.update(runtime='OpenVINO network + ORT DSP FP32', threads=threads)
        row['peak_errors'] = {}
        for crop in (112,64):
            got = infer({**inputs,'crop':np.array([crop],np.int64)})
            row['peak_errors'][str(crop)] = float(np.max(np.abs(got - expected[crop])))
            np.testing.assert_allclose(got,expected[crop],atol=2e-5,rtol=2e-4)
        rows.append(row)
        print(json.dumps(row),flush=True)
        del request, compiled
    result = {'note':'Same FP32 weights, 160 input / 32 output frames; CPU only. Random nonzero input. Not a speech quality test.',
              'versions':{'onnxruntime':ort.__version__,'openvino':ov.__version__},'rows':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__': main()
