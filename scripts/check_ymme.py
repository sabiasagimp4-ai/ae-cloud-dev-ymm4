#!/usr/bin/env python3
"""Check YMM4 packages before they are published.

    python3 scripts/check_ymme.py YMM4_effects_vX.Y.Z.zip --count 44

Takes .ymme files, or a zip that holds them, and fails when a package

- lacks one of its two DLLs or a licence file,
- has a native DLL that imports the VC++ runtime. On a PC without that runtime
  the DLL does not load and the effect passes its input through. .cargo/config.toml
  links the runtime in,
- carries the build machine's user folder (a user name) in a DLL.

Only the files are read: this does not load anything into YMM4.
"""
import argparse
import io
import re
import struct
import sys
import zipfile
from pathlib import Path

LICENCES = ('LICENSE.txt', 'THIRD_PARTY_LICENSES.txt')
VC_RUNTIME = re.compile(r'(vcruntime|msvcp|concrt|ucrtbase|api-ms-win-crt-)', re.I)
USER_FOLDER = re.compile(rb'(?:[A-Za-z]:[\\/]+Users[\\/]+|/home/|/Users/)[A-Za-z0-9._ -]+')


def imports(data):
    """DLL names in the import and delay-import tables of a PE file."""
    try:
        if data[:2] != b'MZ':
            raise ValueError('not a PE file')
        pe = struct.unpack_from('<I', data, 60)[0]
        if data[pe:pe + 4] != b'PE\0\0':
            raise ValueError('not a PE file')
        count, opt_size = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
        opt = pe + 24
        directories = opt + (112 if struct.unpack_from('<H', data, opt)[0] == 0x20B else 96)
        sections = [struct.unpack_from('<IIII', data, opt + opt_size + 40 * i + 8) for i in range(count)]

        def offset(rva):
            for vsize, start, size, raw in sections:
                if start <= rva < start + max(vsize, size):
                    return rva - start + raw
            raise ValueError(f'address {rva:#x} is outside every section')

        names = []
        for index, step, name_at in ((1, 20, 12), (13, 32, 4)):
            table = struct.unpack_from('<I', data, directories + 8 * index)[0]
            if not table:
                continue
            entry = offset(table)
            while name := struct.unpack_from('<I', data, entry + name_at)[0]:
                start = offset(name)
                names.append(data[start:data.index(b'\0', start)].decode('ascii'))
                entry += step
        return names
    except (struct.error, UnicodeDecodeError) as e:
        raise ValueError(f'broken PE file ({e})') from e


def user_folders(data):
    # Strings in a .NET DLL are UTF-16: look at both byte alignments too.
    texts = (data, data[::2], data[1::2])
    return sorted({m.group().decode('ascii') for text in texts for m in USER_FOLDER.finditer(text)})


def check_ymme(name, data):
    """Problems of one .ymme package, as readable lines."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {path.replace('\\', '/').rsplit('/', 1)[-1]: z.read(path) for path in z.namelist()}
    except zipfile.BadZipFile as e:
        return [f'{name}: not a zip file ({e})']
    problems = [f'{name}: {licence} is missing' for licence in LICENCES if licence not in files]
    dlls = {path: body for path, body in files.items() if path.lower().endswith('.dll')}
    native = [path for path in dlls if path.lower().endswith('_ffi.dll')]
    if len(native) != 1 or len(dlls) != 2:
        problems.append(f'{name}: expected the plug-in DLL and one *_ffi.dll, found {sorted(dlls) or "no DLL"}')
    for path, body in sorted(dlls.items()):
        try:
            runtime = [dll for dll in imports(body) if VC_RUNTIME.match(dll)]
        except ValueError as e:
            problems.append(f'{name}: {path}: {e}')
            continue
        if runtime:
            problems.append(f'{name}: {path} needs the VC++ runtime ({", ".join(runtime)})')
        if folders := user_folders(body):
            problems.append(f'{name}: {path} contains {folders[0]}')
    return problems


def check_file(path):
    """(number of packages, problems) of a .ymme file or a zip of them."""
    path = Path(path)
    if path.suffix.lower() == '.ymme':
        return 1, check_ymme(path.name, path.read_bytes())
    count, problems = 0, []
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            if member.lower().endswith('.ymme'):
                count += 1
                problems += check_ymme(member.rsplit('/', 1)[-1], z.read(member))
    return count, problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+')
    parser.add_argument('--count', type=int, help='how many packages there must be')
    args = parser.parse_args(argv)
    total, problems = 0, []
    for path in args.files:
        count, found = check_file(path)
        total += count
        problems += found
    if args.count is not None and total != args.count:
        problems.append(f'expected {args.count} packages, found {total}')
    if not total:
        problems.append('no .ymme package found')
    for line in problems:
        print(f'FAIL {line}')
    print(f'{total} packages, {len(problems)} problems')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
