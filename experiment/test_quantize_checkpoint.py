"""Protect the source checkpoint and previously converted files."""

import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment import quantize_checkpoint as converter


class CheckpointOutputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.src = root / 'original'
        self.dest = root / 'converted'
        self.src.mkdir()
        self.dest.mkdir()
        self.shard = self.src / 'model.safetensors'
        self.shard.write_bytes(b'original')

    def test_source_directory_and_alias_are_rejected(self):
        alias = self.dest / 'original'
        alias.symlink_to(self.src, target_is_directory=True)
        for path in (self.src, alias):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'different directories'):
                converter.convert_checkpoint(self.src, path)
        self.assertEqual(self.shard.read_bytes(), b'original')

    def test_shard_writer_rejects_file_aliases(self):
        symlink = self.dest / 'symbolic'
        symlink.symlink_to(self.shard)
        hardlink = self.dest / 'hard'
        os.link(self.shard, hardlink)
        for path in (self.shard, symlink, hardlink):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'overwrite source shard'):
                converter.convert_shard(self.shard, path)
        self.assertEqual(self.shard.read_bytes(), b'original')

    def test_populated_and_linked_destinations_rejected_before_conversion(self):
        output = self.dest / self.shard.name
        os.link(self.shard, output)
        stale = self.dest / 'previous.safetensors'
        stale.write_bytes(b'previous')
        alias = self.dest.parent / 'alias'
        empty = self.dest.parent / 'empty'
        empty.mkdir()
        alias.symlink_to(empty, target_is_directory=True)
        dangling = self.dest.parent / 'dangling'
        dangling.symlink_to(self.dest.parent / 'missing', target_is_directory=True)
        with patch.object(converter, 'write_checkpoint') as write:
            for path in (self.dest, alias, dangling):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'new or empty'):
                    converter.convert_checkpoint(self.src, path)
            write.assert_not_called()
        self.assertTrue(output.samefile(self.shard))
        self.assertEqual(stale.read_bytes(), b'previous')
        self.assertEqual(list(empty.iterdir()), [])

    def test_failed_conversion_cleans_up_staging(self):
        def fail_after_shard(src, stage):
            (stage / self.shard.name).write_bytes(b'incomplete')
            raise EOFError('Truncated checkpoint tensor')

        before = set(self.dest.parent.iterdir())
        for dest in (self.dest, self.dest.parent / 'new'):
            with self.subTest(dest=dest), patch.object(converter, 'write_checkpoint', fail_after_shard):
                with self.assertRaises(EOFError):
                    converter.convert_checkpoint(self.src, dest)
                self.assertEqual(set(dest.parent.iterdir()), before)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_publishes_complete_directory_for_new_and_empty_destinations(self):
        for dest in (self.dest, self.dest.parent / 'new'):
            with self.subTest(dest=dest):
                def write_shard_and_index(src, stage):
                    (stage / self.shard.name).write_bytes(b'converted')
                    (stage / 'index.json').write_text('{}')
                    self.assertTrue(not dest.exists() or not any(dest.iterdir()))

                with patch.object(converter, 'write_checkpoint', write_shard_and_index):
                    converter.convert_checkpoint(self.src, dest)
                self.assertEqual((dest / self.shard.name).read_bytes(), b'converted')
                self.assertEqual((dest / 'index.json').read_text(), '{}')
        self.assertEqual(self.shard.read_bytes(), b'original')

    def test_concurrent_publisher_keeps_its_complete_checkpoint(self):
        def concurrent_write(src, stage):
            (stage / self.shard.name).write_bytes(b'converted')
            (self.dest / 'winner.safetensors').write_bytes(b'first')

        with patch.object(converter, 'write_checkpoint', concurrent_write), self.assertRaises(OSError) as error:
            converter.convert_checkpoint(self.src, self.dest)
        self.assertIn(error.exception.errno, (errno.ENOTEMPTY, errno.EEXIST))
        winner = self.dest / 'winner.safetensors'
        self.assertEqual(list(self.dest.iterdir()), [winner])
        self.assertEqual(winner.read_bytes(), b'first')


if __name__ == '__main__':
    unittest.main()
