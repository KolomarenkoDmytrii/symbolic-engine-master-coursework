from __future__ import annotations

import logging
import os
from pathlib import Path
import json

import retrico

from ..config import ExtractionSettings, RstSettings
from ..docs.rst_loading import find_rst_files
from ..docs.text_extraction import RstTextExtractor
from .merge import merge_json_arrays
from .pipeline import build_pipeline

logger = logging.getLogger(__name__)


def _ingest_cached_parts(
    part_paths: list[Path],
    settings: ExtractionSettings,
) -> None:
    """Restore graph data from existing RetriCo JSON exports."""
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
        graph_store = _resolve_graph_store(settings.graph_store)
        retrico.ingest_data(
            data=records,
            store_config=graph_store,
        )
        logger.info("Re-ingested %d cached exports into the graph store", len(records))


def _resolve_graph_store(graph_store_cfg: object) -> object:
    """Ensure graph_store config is passed in a format accepted by RetriCo."""
    if isinstance(graph_store_cfg, dict):
        return retrico.GraphStoreConfig(**graph_store_cfg)
    return graph_store_cfg


def _build_community_index(settings: ExtractionSettings) -> None:
    model = settings.model
    graph_store = _resolve_graph_store(settings.graph_store)

    builder = retrico.RetriCoCommunity(name=f"{settings.builder_name}_communities")
    builder.graph_store(graph_store)
    builder.vector_store(retrico.GraphDBVectorConfig())

    # Keep the existing extraction components and graph_writer configuration.
    # builder.graph_writer(json_output=json_path)

    # Add entity embeddings to the graph-building pipeline.
    # builder.entity_embedder(
    #     embedding_method="sentence_transformer",
    #     model_name="all-MiniLM-L6-v2",
    # )

    builder.detector(
        method="leiden",
        levels=1,
        resolution=1.0,
    )
    builder.summarizer(
        base_url=model.base_url,
        api_key=model.api_key,
        model=model.model,
        top_k=10,
        temperature=model.temperature,
    )
    builder.embedder(
        embedding_method="sentence_transformer",
        model_name="all-MiniLM-L6-v2",
    )

    executor = builder.build()

    # executor = builder.build(verbose=True)
    executor.run()


def extract_facts(
    docs_root: Path,
    settings: ExtractionSettings,
    rst_settings: RstSettings,
    output_dir: Path | None = None,
    force_rebuild_communities: bool = True,
    rebuild_graph_from_cache: bool = True,
) -> Path:
    """Extract facts, merge JSON exports, then build the community index."""
    out = output_dir or (docs_root / "output")
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    merged_path = out / "facts.json"

    rst_files = sorted(find_rst_files(docs_root))
    if not rst_files:
        logger.warning("No .rst files found under %s", docs_root)
        merged_path.write_text(
            '{"entities": [], "relations": []}\n',
            encoding="utf-8",
        )
        return merged_path

    logger.info("Found %d .rst files under %s", len(rst_files), docs_root)

    # # Pass rst_settings if RstTextExtractor supports configuration; fallback safely otherwise
    # try:
    #     extractor = RstTextExtractor(rst_settings)
    # except TypeError:
    #     extractor = RstTextExtractor()

    # Instantiate RstTextExtractor without arguments as it does not use RstSettings
    extractor = RstTextExtractor()

    part_paths: list[Path] = []
    cached_part_paths: list[Path] = []
    has_new_extractions = False

    for idx, rst_file in enumerate(rst_files, start=1):
        rel = rst_file.relative_to(docs_root)
        slug = str(rel.with_suffix("")).replace(os.sep, "__")
        json_path = parts_dir / f"{slug}.json"

        if json_path.exists():
            logger.info(
                "[%d/%d] Skipping %s (already processed)",
                idx,
                len(rst_files),
                rel,
            )
            part_paths.append(json_path)
            cached_part_paths.append(json_path)
            continue

        try:
            plain_text = extractor.extract(rst_file)
        except Exception:
            logger.exception(
                "[%d/%d] Failed to parse RST %s",
                idx,
                len(rst_files),
                rel,
            )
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
        pipeline = build_pipeline(settings, json_path=json_path)

        try:
            pipeline.run(texts=[source_text])
        except Exception:
            logger.exception(
                "[%d/%d] Extraction failed for %s",
                idx,
                len(rst_files),
                rel,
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

    logger.info("Merging %d part files into %s", len(part_paths), merged_path)
    merge_json_arrays(part_paths, merged_path)

    graph_restored = False
    if rebuild_graph_from_cache and cached_part_paths:
        _ingest_cached_parts(cached_part_paths, settings)
        graph_restored = True

    if not part_paths:
        logger.warning("No fact part files were produced; skipping community detection")
        return merged_path

    # Avoid re-running expensive LLM community summarization if nothing changed
    if not has_new_extractions and not force_rebuild_communities and not graph_restored:
        logger.info("No new facts extracted; skipping community index rebuild")
        return merged_path

    logger.info("Building communities in the configured graph store")
    try:
        _build_community_index(settings)
    except Exception as exc:
        logger.exception("Community detection/indexing failed")
        raise RuntimeError(
            "Fact extraction completed, but community indexing failed"
        ) from exc

    logger.info("Done. Merged graph written to %s", merged_path)
    return merged_path
