from pathlib import Path

from .artifacts import file_sha256, json_sha256


def embedding_identity(model_name, encoder):
    first_module = encoder[0]
    transformer_config = getattr(getattr(first_module, "auto_model", None), "config", None)
    identity = {
        "name": str(model_name),
        "revision": getattr(transformer_config, "_commit_hash", None),
        "max_seq_length": encoder.max_seq_length,
        "dimension": encoder.get_sentence_embedding_dimension(),
    }
    directory = Path(model_name)
    if directory.is_dir():
        suffixes = {".safetensors", ".bin", ".pt", ".json", ".txt", ".model", ".onnx"}
        files = {
            path.relative_to(directory).as_posix(): file_sha256(path)
            for path in directory.rglob("*") if path.is_file() and path.suffix in suffixes
            and not {".cache", ".git"}.intersection(path.relative_to(directory).parts)
        }
        identity["local_files_sha256"] = json_sha256(files)
    return identity
