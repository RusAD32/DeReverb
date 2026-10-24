#!/usr/bin/env python3
"""Partition the unchanged waveform graph for efficient mixed CPU execution."""
import hashlib
import json
from pathlib import Path
import onnx
from onnx import utils

ROOT=Path(__file__).resolve().parents[1]
FEATURES='/Reshape_2_output_0'
MASK='/network/Pad_output_0'
SPECS=[f'/Conv_{i}_output_0' for i in range(2,6)]


def main():
    source=ROOT/'Models/uvr_dereverb_44100_wave.onnx'
    original={x.name:x.SerializeToString() for x in onnx.load(source).graph.initializer}
    manifest={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    for name, inputs, outputs in [
        ('analysis',['wave'],[FEATURES,*SPECS]),
        ('mask',[FEATURES],[MASK]),
        ('synthesis',['crop',MASK,*SPECS],['clean'])]:
        dest=ROOT/f'Models/uvr_{name}.onnx'
        utils.extract_model(str(source),str(dest),inputs,outputs)
        model=onnx.load(dest)
        rename={FEATURES:'features',MASK:'mask',**{s:f'spec{i}' for i,s in enumerate(SPECS)}}
        for node in model.graph.node:
            for names in (node.input,node.output):
                for i,n in enumerate(names):names[i]=rename.get(n,n)
        for values in (model.graph.input,model.graph.output,model.graph.value_info,model.graph.initializer):
            for v in values:v.name=rename.get(v.name,v.name)
        assert all(original[x.name] == x.SerializeToString() for x in model.graph.initializer)
        onnx.checker.check_model(model)
        onnx.save(model,dest)
        manifest[name]={'file':dest.name,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (ROOT/'Models/uvr_pipeline_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
