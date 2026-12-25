def node_source_chunks(properties):
    """Keep the published single-source field readable alongside new source lists."""
    if properties.get("source_chunk_ids"):
        return properties["source_chunk_ids"]
    chunk_id = properties.get("chunk id")
    return [chunk_id] if chunk_id else []
