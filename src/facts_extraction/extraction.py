"""
The facts extraction from RST documents and building a knowledge graph.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import json

import retrico
from retrico.core.dag import DAGExecutor

from ..config import ExtractionSettings
from ..docs.text_extraction import exctract_text, find_rst_files

logger = logging.getLogger(__name__)


def _build_grah_extractor(
    settings: ExtractionSettings, json_path: Path | None = None
) -> DAGExecutor:
    """
    Build a RetriCo pipeline that writes extracted graph data to a graph database and JSON.

    Args:
        settings (ExtractionSettings): The graph extraction settings object.
        json_path (Path | None): A path to a JSON export. If not provided,
        a JSON export is saved at `output/tmp.json`.
    """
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

    builder.graph_writer(json_output=str(json_path) if json_path else "output/tmp.json")
    return builder.build(verbose=True)


def _ingest_cached_parts(
    part_paths: list[Path],
    settings: ExtractionSettings,
) -> None:
    """Restore graph data from existing RetriCo JSON exports.

    Args:
        part_paths (list[Path]): A list of paths to files of JSON exports.
        settings (ExtractionSettings): The graph extraction settings object.
    """
    records: list[dict] = []

    for path in part_paths:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)

        if isinstance(payload, dict):
            records.append(payload)
        elif isinstance(payload, list):
            records.extend(item for item in payload if isinstance(item, dict))
        else:
            raise TypeError(
                f"Unexpected JSON format in {path}: {type(payload).__name__}"
            )

    if records:
        graph_store = settings.graph_store
        retrico.ingest_data(
            data=records,
            store_config=graph_store,
        )
        logger.info("Re-ingested %d cached exports into the graph store", len(records))


def _build_community_index(settings: ExtractionSettings) -> None:
    """Build index of a knowledge graph communities, that is used for graph search.

    Args:
        settings (ExtractionSettings): The graph extraction settings object.
    """
    model = settings.model
    graph_store = settings.graph_store

    builder = retrico.RetriCoCommunity(name=f"{settings.builder_name}_communities")
    builder.graph_store(graph_store)
    builder.vector_store(retrico.GraphDBVectorConfig())

    # Set up communitu decector method and its settings.
    builder.detector(
        method="leiden",
        levels=1,
        resolution=1.0,
    )
    # LLM summarizer of a particular community
    builder.summarizer(
        base_url=model.base_url,
        api_key=model.api_key,
        model=model.model,
        top_k=10,
        temperature=model.temperature,
    )
    # Settings for sentence embeddings
    builder.embedder(
        embedding_method="sentence_transformer",
        model_name="all-MiniLM-L6-v2",
    )

    executor = builder.build()
    executor.run()


def _process_rst_files(
    docs_root: Path,
    parts_dir: Path,
    settings: ExtractionSettings,
) -> tuple[list[Path], list[Path], bool]:
    """
    Process RST files, extract text, and run the extraction pipeline.

    Args:
        docs_root (Path): Path to a directory with processed documents.
        parts_dir (Path): Path to directory where parts of graph extraction are stored.
        settings (ExtractionSettings): The graph extraction settings object.

    Returns:
        tuple[list[Path], list[Path], bool]:
            1) JSON exports of particular documents extraction.
            2) Paths to cached exports.
            3) Whether new exports were produced.
    """
    rst_files = sorted(find_rst_files(docs_root))
    if not rst_files:
        logger.warning("No .rst files found under %s", docs_root)
        return [], [], False

    logger.info("Found %d .rst files under %s", len(rst_files), docs_root)

    part_paths: list[Path] = []
    cached_part_paths: list[Path] = []
    has_new_extractions = False

    for idx, rst_file in enumerate(rst_files, start=1):
        rel = rst_file.relative_to(docs_root)
        json_path = parts_dir / f"{str(rel.with_suffix("")).replace(os.sep, "__")}.json"

        if json_path.exists():
            logger.info(
                "[%d/%d] Skipping %s (already processed)", idx, len(rst_files), rel
            )
            part_paths.append(json_path)
            cached_part_paths.append(json_path)
            continue

        try:
            plain_text = exctract_text(rst_file)
        except OSError:
            logger.exception("[%d/%d] Failed to parse RST %s", idx, len(rst_files), rel)
            continue

        if not plain_text or not plain_text.strip():
            logger.info("[%d/%d] Skipping empty file %s", idx, len(rst_files), rel)
            continue

        logger.info(
            "[%d/%d] Extracting facts from %s (%d chars)",
            idx,
            len(rst_files),
            rel,
            len(plain_text),
        )
        source_text = f"Source: {rel}\n\n{plain_text}"
        pipeline = _build_grah_extractor(settings, json_path=json_path)

        try:
            pipeline.run(texts=[source_text])
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "[%d/%d] Extraction failed for %s", idx, len(rst_files), rel
            )
            continue

        if json_path.exists():
            part_paths.append(json_path)
            has_new_extractions = True
        else:
            logger.warning(
                "[%d/%d] Pipeline completed but did not create %s",
                idx,
                len(rst_files),
                json_path,
            )

    return part_paths, cached_part_paths, has_new_extractions


def extract_facts(
    docs_root: Path,
    settings: ExtractionSettings,
    output_dir: Path | None = None,
    force_rebuild_communities: bool = True,
    rebuild_graph_from_cache: bool = True,
) -> None:
    """
    Extract facts from documents to the knowledge graph, merge JSON exports,
    then build the community index.

    Args:
        docs_root (Path): Path to a directory with processed documents.
        settings (ExtractionSettings): The graph extraction settings object.
        output_dir (Path | None): A path to a directory where exports are stored, if provided.
            Otherwise exports are stored into `docs_root / "output"` directory.
        force_rebuild_communities (bool): If true, communites are reindexed.
        rebuild_graph_from_cache (bool): If true, the knowlefge graph is rebuild
            from cached JSON exports.
    """
    out = output_dir or (docs_root / "output")
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    part_paths, cached_part_paths, has_new_extractions = _process_rst_files(
        docs_root, parts_dir, settings
    )

    graph_restored = False
    if rebuild_graph_from_cache and cached_part_paths:
        _ingest_cached_parts(cached_part_paths, settings)
        graph_restored = True

    if not part_paths:
        logger.warning("No fact part files were produced; skipping community detection")
        return

    if not has_new_extractions and not force_rebuild_communities and not graph_restored:
        logger.info("No new facts extracted; skipping community index rebuild")
        return

    logger.info("Building communities in the configured graph store")
    try:
        _build_community_index(settings)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.exception("Community detection/indexing failed")
        raise RuntimeError(
            "Fact extraction completed, but community indexing failed"
        ) from exc

    logger.info("The knowledge graph extraction is done")
