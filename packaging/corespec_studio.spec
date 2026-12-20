from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs
root=Path(SPECPATH).parent
src=root/'src'
r=src/'corespec_mapper/resources'
datas=[(str(r/f),'corespec_mapper/resources') for f in ['corespec_logo.ico','corespec_spectral_v5.sqlite3']]
datas += [(str(r/'core_mask_model_v2/model_manifest.json'),'corespec_mapper/resources/core_mask_model_v2'),(str(src/'corespec_mapper/studio/guide.md'),'corespec_mapper/studio'),(str(root/'tools/studio-model.onnx'),'.')]
a=Analysis([str(root/'packaging/corespec_studio_launcher.py')],pathex=[str(src)],binaries=collect_dynamic_libs('onnxruntime'),datas=datas,excludes=['torch','matplotlib','pandas','IPython','tkinter','sympy','pytest','PyQt5','PyQt6'])
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='CoreSpecMapper',console=False,upx=False,icon=str(r/'corespec_logo.ico'))
coll=COLLECT(exe,a.binaries,a.datas,upx=False,name='CoreSpecMapper')
