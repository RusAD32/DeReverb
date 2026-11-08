#!/usr/bin/env python3
"""Package Windows artifacts, retaining their private inference DLLs and notices."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
p=argparse.ArgumentParser();p.add_argument('--build-dir',type=Path,default=Path(__file__).resolve().parents[1]/'build/windows-cross-x64');a=p.parse_args()
b=a.build_dir;artifacts=b/'DeReverb_artefacts/Release'
manifest_path=artifacts/'VST3/DeReverb.vst3/Contents/Resources/moduleinfo.json'
manifest=json.loads(re.sub(r',\s*([}\]])',r'\1',manifest_path.read_text()))
version=manifest['Version']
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
  z.writestr('INSTALL.txt',f'DeReverb {version}, Windows x64 Release\n\nInstall the current Microsoft Visual C++ 2015-2022 x64 Redistributable:\nhttps://aka.ms/vs/17/release/vc_redist.x64.exe\n\nVST3: copy the complete DeReverb.vst3 folder to C:\\Program Files\\Common Files\\VST3 and rescan in your host.\nStandalone: extract the whole archive and run DeReverb.exe.\nKeep all bundled DLLs and license files with the plugin/application.\nModels are embedded; no model download or Python installation is needed at runtime.\n')
 print(f'{output} ({output.stat().st_size:,} bytes)',flush=True)
