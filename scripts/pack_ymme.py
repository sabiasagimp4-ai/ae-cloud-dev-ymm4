#!/usr/bin/env python3
"""Pack the built DLLs into .ymme files and one release zip.

    python scripts/pack_ymme.py --native DIR --managed DIR --ymm4 4.58.0.0 --out dist

Every tracks/*/ymm4/*.csproj gives one <AssemblyName>.ymme with the plug-in DLL,
its *_ffi.dll and the licences. The version is packaging/version.txt.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Not in the release: these are developed in ae-cloud-dev only.
EXCLUDED = {'DiffusionCurvesYmm4', 'PhysarumYmm4', 'SaOidnYmm4', 'SeamCarvingYmm4', 'SlicSuperpixelsYmm4'}


def projects(root=ROOT):
    """{plug-in name: native DLL name}, read from the project files."""
    found = {}
    for path in sorted(root.glob('tracks/*/ymm4/*.csproj')):
        text = path.read_text(encoding='utf-8')
        name = re.search(r'<AssemblyName>(\w+)</AssemblyName>', text)[1]
        if name in EXCLUDED:
            continue
        native = set(re.findall(r'\w+_ffi\.dll', text))
        if len(native) != 1:
            raise ValueError(f'{path}: expected one *_ffi.dll, found {sorted(native)}')
        found[name] = native.pop()
    return found


def find(folder, name):
    hits = {p.read_bytes() for p in Path(folder).rglob(name) if p.is_file()}
    if len(hits) != 1:
        raise FileNotFoundError(f'{name}: {len(hits)} different files under {folder}')
    return hits.pop()


def windows_text(text, bom=False):
    return ('\ufeff' if bom else '').encode() + text.replace('\r\n', '\n').replace('\n', '\r\n').encode()


def pack(native, managed, ymm4, out, root=ROOT):
    version = (root / 'packaging/version.txt').read_text().strip()
    licences = {
        'LICENSE.txt': windows_text((root / 'LICENSE').read_text(encoding='utf-8')),
        'THIRD_PARTY_LICENSES.txt': windows_text(
            (root / 'packaging/THIRD_PARTY_LICENSES.txt').read_text(encoding='utf-8')),
    }
    readme = (root / 'packaging/README.txt').read_text(encoding='utf-8')
    readme = readme.replace('{version}', version).replace('{ymm4}', ymm4)
    packages = {}
    for name, ffi in projects(root).items():
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr(f'{name}/{name}.dll', find(managed, f'{name}.dll'))
            z.writestr(f'{name}/{ffi}', find(native, ffi))
            for licence, text in licences.items():
                z.writestr(f'{name}/{licence}', text)
        packages[f'{name}.ymme'] = data.getvalue()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folder = f'YMM4_effects_v{version}'
    path = out / f'{folder}.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        z.writestr(f'{folder}/README.txt', windows_text(readme, bom=True))
        for name, data in (licences | packages).items():
            z.writestr(f'{folder}/{name}', data)
    files = packages | {path.name: path.read_bytes()}
    (out / 'MANIFEST.json').write_text(json.dumps({'version': version, 'files': [
        {'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        for name, data in files.items()]}, indent=2) + '\n')
    return path, len(packages)


def main():
    parser = argparse.ArgumentParser()
    for name in ('--native', '--managed', '--ymm4', '--out'):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    path, count = pack(args.native, args.managed, args.ymm4, args.out)
    print(f'{path}: {count} packages')


if __name__ == '__main__':
    sys.exit(main())
