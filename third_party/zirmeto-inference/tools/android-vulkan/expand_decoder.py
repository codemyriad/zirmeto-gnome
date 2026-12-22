"""Prepare the Adreno benchmark model locally. Never distribute expanded weights."""

import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np

NANO = "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81"


def expand(source, target):
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != NANO:
            raise ValueError("Expected Zirmeto Cohere Nano Q4_K_M")
    model = gguf.GGUFReader(str(source))
    writer = gguf.GGUFWriter(str(target), model.fields["general.architecture"].contents())
    for name, field in model.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        subtype = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(name, field.contents(), field.types[0], subtype)

    for t in model.tensors:
        if t.name.startswith("dec.") and t.tensor_type not in (
            gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16
        ):
            # Reuse the native Vulkan F16 vector path across generated tokens.
            data = gguf.dequantize(t.data, t.tensor_type).astype(np.float16)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite weights in {t.name}")
            writer.add_tensor(t.name, data)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    # Refuse to overwrite the input, another model or an existing symlink.
    with target.open("xb"):
        pass
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    expand(args.source, args.target)
