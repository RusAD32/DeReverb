#!/usr/bin/env python3
"""Link a private benchmark executable; patch only its one temporal-result call."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=Path('/home/rusad/DeVerberate3Linux')
OUT=ROOT/'validation-output/standard-model-comparison-20261027'


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    source=ORIGINAL/'analysis/DeVerberate3-mac-x64'
    assert digest(source)=='b307ac8c93a4c33384d6660836bebc274fd379755c82200f55af4de1538bf759'
    executable=OUT/'acon-temporal-ablation-unpatched'
    subprocess.run(['g++','-std=c++17','-O2','-g',str(ROOT/'Tests/AconTemporalAblation.cpp'),
        str(ROOT/'Tests/AconTemporalHook.S'),'-I'+str(ORIGINAL/'engine'),str(ORIGINAL/'build/libdeverberate_engine.a'),
        '-Wl,-T,'+str(ORIGINAL/'engine/linker.ld'),'-Wl,--no-as-needed','-lc++','-lc++abi','-pthread','-ldl','-lm','-o',str(executable)],check=True)
    syms={}
    for line in subprocess.check_output(['nm','-n',str(executable)],text=True).splitlines():
        fields=line.split()
        if len(fields)==3 and fields[2] in ('deverb_image','acon_temporal_hook'):
            syms[fields[2]]=int(fields[0],16)
    at=syms['deverb_image']+0x52e57f
    data=bytearray(executable.read_bytes())
    assert data[:6]==b'\x7fELF\x02\x01'
    phoff=struct.unpack_from('<Q',data,32)[0]
    entsize,count=struct.unpack_from('<HH',data,54)
    offset=None
    for i in range(count):
        typ,flags,off,va,pa,filesz,memsz,align=struct.unpack_from('<IIQQQQQQ',data,phoff+i*entsize)
        if typ==1 and va<=at<va+filesz: offset=off+at-va
    assert offset is not None
    original=bytes(data[offset:offset+5]); assert original==source.read_bytes()[0x52e57f:0x52e584]==bytes.fromhex('e84c280000')
    replacement=b'\xe8'+struct.pack('<i',syms['acon_temporal_hook']-(at+5))
    data[offset:offset+5]=replacement
    patched=OUT/'acon-temporal-ablation'
    patched.write_bytes(data); patched.chmod(0o755)
    ledger=dict(original_image_sha256=digest(source),archive_sha256=digest(ORIGINAL/'build/libdeverberate_engine.a'),
        original_renderer_sha256=digest(ORIGINAL/'engine/render'),patched_renderer_sha256=digest(patched),
        unpatched_renderer_sha256=digest(executable),image_offset='0x52e57f',original_target='0x530dd0',
        original_bytes=original.hex(),patched_bytes=replacement.hex(),original_artifacts_modified=False,
        sources={str(p):digest(p) for p in [ROOT/'Tests/AconTemporalAblation.cpp',ROOT/'Tests/AconTemporalHook.S',Path(__file__)]},
        definition='Replace final temporal sum with raw queued removal mask; retain final bounds and all other original DSP. Full control calls the original sum at the same point. Hash raw masks to verify unchanged neural predictions.')
    (OUT/'ablation-build.json').write_text(json.dumps(ledger,indent=2)+'\n')
    print(json.dumps(ledger,indent=2))


if __name__=='__main__': main()
