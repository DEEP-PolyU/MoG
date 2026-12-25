from pathlib import Path

from ...utils.artifacts import file_sha256, json_sha256, source_version


def _model_identity(client):
    endpoint = getattr(client, "llm_base_url", None)
    return {
        "name": getattr(client, "llm_model", None),
        "provider": getattr(client, "openai_provider", None),
        "endpoint_sha256": json_sha256(endpoint),
    }


def build_run_manifest(config, retriever, qa_pairs, schema_path, decomposer, generator):
    root = Path(__file__).resolve().parents[3]
    effective = config.to_dict()
    chunk_path = getattr(retriever, "chunk_file", None)
    if chunk_path is None:
        chunk_path = Path(retriever.chunks_dir) / f"{retriever.dataset_name}.txt"
    index_inputs = getattr(retriever, "index_inputs", {})
    return {
        "version": source_version(root),
        "settings_sha256": json_sha256({key: effective[key] for key in (
            "retrieval", "embeddings", "mixture_of_graph", "evaluation", "prompts",
        )}),
        "inputs": {
            "graph_sha256": index_inputs.get("graph_sha256") or file_sha256(retriever.data_loader.json_path),
            "chunks_sha256": index_inputs.get("chunks_sha256") or file_sha256(chunk_path),
            "schema_sha256": file_sha256(schema_path),
            "questions_sha256": json_sha256(qa_pairs),
            "index_inputs": index_inputs,
        },
        "models": {
            "decomposer": _model_identity(decomposer),
            "generator_and_judge": _model_identity(generator),
            "embedding": config.embeddings.model_name,
        },
    }
