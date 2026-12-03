"""Convert the official pinned BF16 tensors on CPU, a few MiB of rows at a time.

The normal MLX loader sanitizes the original Hugging Face names, convolution
layouts and norm convention when it opens these files. Only dense 2D weight
matrices change precision. The upstream CUDA speculative draft is unused.
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

import mlx.core as mx
import numpy as np


BLOCK_BYTES = 8 * 1024 * 1024
ITEM_BYTES = {"BF16": 2, "F32": 4, "U32": 4}


def head(file):
    size, = struct.unpack('<Q', file.read(8))
    header = json.loads(file.read(size))
    header.pop('__metadata__', None)
    return 8 + size, header


def outputs(name, tensor):
    shape = tensor['shape']
    dtype = tensor['dtype']
    if name.startswith('mtp.'):
        return {}
    if len(shape) != 2 or not name.endswith('.weight') or shape[1] % 64:
        return {name: (dtype, shape)}
    rows, width = shape
    assert width % 64 == 0 and dtype == 'BF16', (name, shape, dtype)
    module = name.removesuffix('.weight')
    return {name: ('U32', [rows, width // 8]),
            module + '.scales': ('BF16', [rows, width // 64]),
            module + '.biases': ('BF16', [rows, width // 64])}


def copy_exact(source, target, length):
    while length:
        size = min(length, BLOCK_BYTES)
        chunk = source.read(size)
        if len(chunk) != size:
            raise EOFError('Truncated checkpoint tensor')
        target.write(chunk)
        length -= size


def convert_shard(path, dest):
    if dest.exists() and path.samefile(dest):
        raise ValueError(f'Output would overwrite source shard: {path}')
    with path.open('rb') as src, dest.open('w+b') as out:
        base, tensors = head(src)
        specs = {k: outputs(k, v) for k, v in tensors.items()}
        header = {}
        size = 0
        for output in specs.values():
            for key, (dtype, shape) in output.items():
                end = size + math.prod(shape) * ITEM_BYTES[dtype]
                header[key] = dict(dtype=dtype, shape=shape, data_offsets=[size, end])
                size = end
        header_bytes = json.dumps(header, separators=(',', ':')).encode()
        header_bytes += b' ' * (-len(header_bytes) % 8)
        out.write(struct.pack('<Q', len(header_bytes)))
        out.write(header_bytes)
        data = out.tell()
        out.truncate(data + size)
        quantized = 0
        first_sample = True
        for key, tensor in tensors.items():
            spec = specs[key]
            if not spec:
                continue
            left, right = tensor['data_offsets']
            src.seek(base + left)
            if len(spec) == 1:
                out.seek(data + header[key]['data_offsets'][0])
                copy_exact(src, out, right - left)
                continue
            rows, width = tensor['shape']
            assert 2 * rows * width == right - left
            rows_per_batch = max(1, BLOCK_BYTES // (width * 2))
            for row in range(0, rows, rows_per_batch):
                count = min(rows_per_batch, rows - row)
                raw = src.read(count * width * 2)
                batch = mx.array(np.frombuffer(raw, dtype='<u2').reshape(count, width)).view(mx.bfloat16)
                packed = mx.quantize(batch, group_size=64, bits=4)
                mx.eval(*packed)
                if first_sample:
                    original = batch[:1].astype(mx.float32)
                    restored = mx.dequantize(*(x[:1] for x in packed), group_size=64, bits=4).astype(mx.float32)
                    rel_error = (mx.linalg.norm(original - restored) / mx.maximum(mx.linalg.norm(original), 1e-9)).item()
                    assert rel_error < 0.35, (key, rel_error)
                    print(f'{path.name} {key} first row relative L2 error {rel_error:.5f}', flush=True)
                    first_sample = False
                for name, val in zip(spec, packed, strict=True):
                    if val.dtype == mx.bfloat16:
                        val = val.view(mx.uint16)
                    raw_values = memoryview(np.asarray(val)).cast('B')
                    stride = math.prod(header[name]['shape'][1:]) * ITEM_BYTES[header[name]['dtype']]
                    assert len(raw_values) == stride * count
                    out.seek(data + header[name]['data_offsets'][0] + row * stride)
                    out.write(raw_values)
            quantized += 1
        return list(header), size, quantized, sum(len(s) == 0 for s in specs.values())


def write_checkpoint(src, dest):
    mx.set_default_device(mx.cpu)
    index = json.loads((src / 'model.safetensors.index.json').read_text())
    assert len(index['weight_map']) == 775
    weight_map, total, quantized, draft = {}, 0, 0, 0
    for shard in sorted(set(index['weight_map'].values())):
        if Path(shard).name != shard or not shard.endswith('.safetensors'):
            raise ValueError(f'Invalid shard filename in checkpoint index: {shard!r}')
        print(f'Converting {shard}', flush=True)
        names, size, count, dropped = convert_shard(src / shard, dest / shard)
        assert not weight_map.keys() & set(names)
        weight_map.update(dict.fromkeys(names, shard))
        total += size
        quantized += count
        draft += dropped
        print(f'Wrote {size:,} weight bytes to {shard}: {count} quantized matrices', flush=True)
    assert quantized == 334 and draft == 15 and len(weight_map) == 1428, (quantized, draft, len(weight_map))
    for name in ('tokenizer.json', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json', 'chat_template.jinja'):
        shutil.copyfile(src / name, dest / name)
    config = json.loads((src / 'config.json').read_text())
    config['quantization'] = config['quantization_config'] = dict(group_size=64, bits=4, mode='affine')
    (dest / 'config.json').write_text(json.dumps(config))
    (dest / 'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=total), weight_map=weight_map)))
    print(f'Full official inference weights: {total:,} bytes, {len(weight_map)} output tensors, {quantized} matrices in 4-bit affine groups of 64. Omitted {draft} CUDA draft tensors.', flush=True)


def convert_checkpoint(src, dest):
    if dest.exists() and src.samefile(dest):
        raise ValueError('The source and destination must be different directories.')
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError('The destination must be a new or empty directory.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # POSIX rename publishes the whole checkpoint and rejects a populated destination,
    # including one a concurrent conversion finished while these shards were written.
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        staging = Path(temporary)
        write_checkpoint(src, staging)
        staging.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('destination', type=Path, help='New or empty output directory')
    args = p.parse_args()
    convert_checkpoint(args.original, args.destination)


if __name__ == '__main__':
    main()
