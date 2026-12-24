"""Unit tests for scripts/pack_ymme.py."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import check_ymme
import pack_ymme
from test_check_ymme import dll


class Pack(unittest.TestCase):
    def test_every_project_is_packed_and_passes_the_check(self):
        projects = pack_ymme.projects()
        self.assertEqual(len(projects), 44)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'managed/a').mkdir(parents=True)
            (tmp / 'native').mkdir()
            for name, ffi in projects.items():
                (tmp / f'managed/a/{name}.dll').write_bytes(dll(extra=name.encode()))
                (tmp / f'native/{ffi}').write_bytes(dll('KERNEL32.dll'))
            path, count = pack_ymme.pack(tmp / 'native', tmp / 'managed', '9.9.9.9', tmp / 'out')
            self.assertEqual(count, 44)
            self.assertEqual(check_ymme.check_file(path), (44, []))
            with zipfile.ZipFile(path) as z:
                readme = z.read(f'{path.stem}/README.txt').decode('utf-8-sig')
            self.assertIn('v9.9.9.9', readme)
            self.assertNotIn('{', readme)
            manifest = json.loads((tmp / 'out/MANIFEST.json').read_text())
            self.assertEqual(len(manifest['files']), 45)

            (tmp / 'native' / projects.popitem()[1]).unlink()
            with self.assertRaises(FileNotFoundError):
                pack_ymme.pack(tmp / 'native', tmp / 'managed', '9.9.9.9', tmp / 'out')


if __name__ == '__main__':
    unittest.main()
