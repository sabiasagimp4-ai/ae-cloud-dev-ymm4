"""Unit tests for scripts/check_ymme.py: what a YMM4 package must and must not contain."""
import io
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import check_ymme


def dll(*imports, extra=b''):
    """The smallest x64 PE file whose import table names `imports`."""
    base = 0x1000
    table = bytearray(20 * (len(imports) + 1))
    names = bytearray()
    for i, name in enumerate(imports):
        struct.pack_into('<I', table, 20 * i + 12, base + len(table) + len(names))
        names += name.encode() + b'\0'
    data = bytes(table + names) + extra
    opt = bytearray(240)
    struct.pack_into('<H', opt, 0, 0x20B)
    struct.pack_into('<I', opt, 108, 16)
    if imports:
        struct.pack_into('<II', opt, 112 + 8, base, len(table))
    head = bytearray(64)
    head[:2] = b'MZ'
    struct.pack_into('<I', head, 60, 64)
    coff = struct.pack('<4sHHIIIHH', b'PE\0\0', 0x8664, 1, 0, 0, 0, len(opt), 0x2022)
    raw = 64 + len(coff) + len(opt) + 40
    section = struct.pack('<8sIIII', b'.rdata', len(data), base, len(data), raw) + bytes(16)
    return bytes(head) + coff + bytes(opt) + section + data


def ymme(name='Foo', native=None, managed=None, drop=()):
    files = {
        f'{name}/{name}.dll': dll() if managed is None else managed,
        f'{name}/foo_ffi.dll': dll('KERNEL32.dll', 'ntdll.dll') if native is None else native,
        f'{name}/LICENSE.txt': b'MIT',
        f'{name}/THIRD_PARTY_LICENSES.txt': b'...',
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z:
        for path, data in files.items():
            if path.split('/')[1] not in drop:
                z.writestr(path, data)
    return out.getvalue()


class Check(unittest.TestCase):
    def problems(self, **kwargs):
        return check_ymme.check_ymme('Foo.ymme', ymme(**kwargs))

    def test_a_good_package_passes(self):
        self.assertEqual(self.problems(), [])

    def test_a_native_dll_that_needs_the_vc_runtime_fails(self):
        # What v1.2.1 shipped in all 44 packages.
        found = self.problems(native=dll('KERNEL32.dll', 'VCRUNTIME140.dll', 'api-ms-win-crt-heap-l1-1-0.dll'))
        self.assertEqual(len(found), 1)
        self.assertIn('VCRUNTIME140.dll', found[0])
        self.assertIn('api-ms-win-crt-heap-l1-1-0.dll', found[0])

    def test_the_string_alone_is_not_an_import(self):
        self.assertEqual(self.problems(native=dll('KERNEL32.dll', extra=b'vcruntime140.dll')), [])

    def test_a_user_folder_in_a_dll_fails(self):
        for path in (b'C:\\Users\\someone\\x.rs', '\\Users\\someone\\x.cs'.join(['C:', '']).encode('utf-16-le')):
            found = self.problems(managed=dll(extra=path))
            self.assertEqual(len(found), 1, path)
            self.assertIn('someone', found[0])
        self.assertTrue(self.problems(native=dll(extra=b'/home/someone/.cargo/registry')))

    def test_a_missing_file_fails(self):
        self.assertTrue(self.problems(drop=('foo_ffi.dll',)))
        self.assertTrue(self.problems(drop=('LICENSE.txt',)))

    def test_a_dll_that_is_not_a_pe_file_fails(self):
        self.assertTrue(self.problems(native=b'not a dll'))

    def test_a_release_zip_is_checked_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'effects.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('effects/Good.ymme', ymme())
                z.writestr('effects/Bad.ymme', ymme(native=dll('VCRUNTIME140.dll')))
            count, found = check_ymme.check_file(path)
            self.assertEqual(count, 2)
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0].startswith('Bad.ymme'))
            self.assertEqual(check_ymme.main([str(path)]), 1)
            self.assertEqual(check_ymme.main([str(path), '--count', '3']), 1)


if __name__ == '__main__':
    unittest.main()
