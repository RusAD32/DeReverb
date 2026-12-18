#!/usr/bin/env python3
"""Package Windows artifacts, retaining their private inference DLLs and notices."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from release_notices import MODEL_TERMS, verify_notices
p=argparse.ArgumentParser();p.add_argument('--build-dir',type=Path,default=Path(__file__).resolve().parents[1]/'build/windows-cross-x64');a=p.parse_args()
b=a.build_dir;artifacts=b/'DeReverb_artefacts/Release'
manifest_path=artifacts/'VST3/DeReverb.vst3/Contents/Resources/moduleinfo.json'
manifest=json.loads(re.sub(r',\s*([}\]])',r'\1',manifest_path.read_text()))
version=manifest['Version']
verify_notices(artifacts / 'VST3/DeReverb.vst3/Contents/x86_64-win')
verify_notices(artifacts / 'Standalone')
for kind,source in [('VST3',artifacts/'VST3'),('Standalone',artifacts/'Standalone')]:
 output=b/f'DeReverb-{kind}-Windows-x64.zip'
 with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(source.rglob('*')):
   if not f.is_file() or f.suffix.lower() in ('.lib','.pdb','.exp'):continue
   name=f.relative_to(source)
   if f.name=='moduleinfo.json':
    # Steinberg's writer emits trailing commas; serialize strict JSON for tools
    # that do not use the SDK's permissive manifest reader.
    info=json.loads(re.sub(r',\s*([}\]])',r'\1',f.read_text()))
    assert info['Name']=='DeReverb'
    z.writestr(str(name),json.dumps(info,indent=2)+'\n')
   else:z.write(f,name)
  if kind=='VST3':
   z.write(b/'DeReverbVST3FactoryTests.exe','validation/DeReverbVST3FactoryTests.exe')
   if (b/'reaper-check.lua').exists():z.write(b/'reaper-check.lua','validation/reaper-check.lua')
  location='DeReverb.vst3/Contents/x86_64-win/' if kind=='VST3' else ''
  cuda=''
  if (source/location/'onnxruntime_providers_cuda.dll').is_file():
   cuda=('For optional NVIDIA acceleration, make the matching CUDA 12 and cuDNN 9 runtime DLLs '
         'available to the host before launch. Select GPU acceleration in Settings (gear). '
         'CPU processing is available without those DLLs.\n\n')
  install=(r'Copy the entire DeReverb.vst3 folder to C:\Program Files\Common Files\VST3 and rescan in your host.'
           if kind=='VST3' else 'Extract the whole archive and run DeReverb.exe.')
  z.writestr('INSTALL.txt',f'DeReverb {version}, Windows x64 Release\n\n'
             'Install the current Microsoft Visual C++ 2015-2022 x64 Redistributable from\n'
             'https://aka.ms/vs/17/release/vc_redist.x64.exe\n\n'
             f'{install}\nKeep all bundled DLLs with the application. The models are embedded.\n\n'
             f'{cuda}'
             f'{MODEL_TERMS}\nThe complete license is in {location}Licenses/TrainingData/LangswapOpenRAIL.md\n')
 print(f'{output} ({output.stat().st_size:,} bytes)',flush=True)
