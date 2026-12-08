from pathlib import Path
import retrico
from ..config import ExtractionSettings


def build_pipeline(settings: ExtractionSettings, json_path: Path | None = None):
    """Build a retrico pipeline that writes extracted graph data to FalkorDB and JSON."""
    model = settings.model
    entity_labels = list(settings.entity_labels)
    relation_labels = list(settings.relation_labels)

    builder = retrico.RetriCoBuilder(name=settings.builder_name)
    builder.graph_store(settings.graph_store)
    builder.chunker(method=settings.chunk_method)

    builder.ner_llm(
        base_url=model.base_url,
        api_key=model.api_key,
        model=model.model,
        labels=entity_labels,
        temperature=model.temperature,
    )

    builder.relex_llm(
        base_url=model.base_url,
        api_key=model.api_key,
        model=model.model,
        entity_labels=entity_labels,
        relation_labels=relation_labels,
        temperature=model.temperature,
    )

    builder.entity_embedder(
        embedding_method="sentence_transformer",
        model_name="all-MiniLM-L6-v2",
    )

    # builder.community_embedder(
    #     embedding_method="sentence_transformer",
    #     model_name="all-MiniLM-L6-v2",
    # )

    # builder.community_detector(
    #     method="leiden",
    #     levels=1,
    #     resolution=1.0,
    # )

    # builder.community_summarizer(
    #     base_url=model.base_url,
    #     api_key=model.api_key,
    #     model=model.model,
    #     top_k=10,
    #     temperature=model.temperature,
    # )

    # Передаємо початковий json_output, щоб вузол graph_writer гарантовано ініціалізувався в пайплайні
    builder.graph_writer(json_output=str(json_path) if json_path else "output/tmp.json")
    return builder.build(verbose=True)
