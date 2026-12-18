"""Provides organized pipeline for rules extraction from documents."""

from __future__ import annotations

from typing import NamedTuple, TypedDict

import hashlib
import sys
import logging
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.runnables import Runnable

from .models import RuleExtractionStatus
from ..config import RstSettings
from ..docs.text_extraction import RstBlockExtractor, chunk_text
from .compilation import atomic_write_provenance, atomic_write_text, render_prolog
from .extraction import fallback_metadata, invoke_extractor, timed_invoke
from .models import (
    ExtractionInput,
    RuleBatch,
    MetadataInput,
    DocumentMetadata,
    RulesPipelineConfig,
    ProvenanceData,
    ProvenanceResult,
    FileProcessResult,
    PrologRule,
    ProvenanceRecord,
)

logger = logging.getLogger(__name__)


class _ChunckError(TypedDict):
    """Error message per specific chunck number/index."""

    chunk: int
    error: str


class _ChunkExtractionResult(NamedTuple):
    """Extracted by LLM chain rules."""

    rules: list[PrologRule]
    summaries: list[str]
    errors: list[_ChunckError]


def _extract_chunks(
    source: Path,
    chunks: list[str],
    extractor: Runnable[ExtractionInput, RuleBatch],
) -> _ChunkExtractionResult:
    """Extract rules and summaries, recording failures per chunk.

    Args:
        source (Path): A path to a source document. It is used
            to indicate from where rules are extracting.
        chunks (list[str]): A list of chunks from a document to be processed.
        extractor (langchain_core.runnables.Runnable[ExtractionInput, RuleBatch]):
            LangChain LLM chain that extracts rules from a chunk.

    Returns:
        _ChunkExtractionResult:
    """
    all_rules: list[PrologRule] = []
    summaries: list[str] = []
    chunk_errors: list[_ChunckError] = []

    for index, chunk in enumerate(chunks, start=1):
        label = f"{source} extraction chunk {index}/{len(chunks)} ({len(chunk)} chars)"

        try:
            batch = invoke_extractor(extractor, chunk, label)
            all_rules.extend(batch.rules)

            summary = batch.summary.strip()
            if summary:
                summaries.append(summary)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            error_text = f"{type(exc).__name__}: {exc}"
            print(f"ERROR processing chunk {label}: {error_text}", file=sys.stderr)
            chunk_errors.append({"chunk": index, "error": error_text})
            continue

    return _ChunkExtractionResult(
        rules=all_rules, summaries=summaries, errors=chunk_errors
    )


def _deduplicate_rules(all_rules: list[PrologRule]) -> list[PrologRule]:
    """Deduplicate rules by their full rendered Prolog clause.

    Args:
        all_rules (list[PrologRule]): All extracted Prolog rules with possible duplicates.

    Returns:
         list[PrologRule]: The same rules as in `all_rules`, but deduplicated.
    """
    unique_rules: dict[str, PrologRule] = {}

    for rule in all_rules:
        # We use the full rendered clause as the unique key
        clause = render_prolog([rule]).strip()
        if clause not in unique_rules:
            unique_rules[clause] = rule

    return list(unique_rules.values())


def _generate_metadata(
    relative_path: str,
    summaries: list[str],
    metadata_chain: Runnable[MetadataInput, DocumentMetadata],
) -> DocumentMetadata:
    """Generate metadata, falling back if the metadata chain fails.

    Args:
        relative_path(str): A path to a source document.
        summaries (list[str]): A set of summaries what are used for rules search.
        metadata_chain (langchain_core.runnables.Runnable[MetadataInput, DocumentMetadata]):
            A LLM chain that extracts rules metadata.

    Returns:
         DocumentMetadata: Result of `metadata_chain` execution.
    """
    summary_text = "\n".join(f"- {summary}" for summary in summaries)
    if not summary_text:
        summary_text = "No prose summaries were produced."

    try:
        return timed_invoke(
            f"{relative_path} metadata",
            metadata_chain,
            MetadataInput(source_path=relative_path, summaries=summary_text),
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(
            f"WARNING: metadata generation failed for {relative_path}: {exc}",
            file=sys.stderr,
        )
        return fallback_metadata(relative_path)


def _write_provenance(data: ProvenanceData) -> ProvenanceResult:
    """Calculate status and write the provenance JSON file.

    Args:
        data (ProvenanceData): Metadata of extracted rules.

    Returns:
        ProvenanceResult: A description of a rule artifact.
    """
    provenance_path = Path(f"{data.output_path}.json")
    source_hash = hashlib.sha256(data.source.read_bytes()).hexdigest()

    status: RuleExtractionStatus = "complete"
    if data.chunk_errors and not data.rules:
        status = "failed"
    elif data.chunk_errors:
        status = "partial"

    generated_at = datetime.now(timezone.utc).isoformat()

    atomic_write_provenance(
        provenance_path,
        ProvenanceRecord(
            source_path=data.relative_path,
            source_sha256=source_hash,
            description=data.metadata.description,
            domain=data.metadata.domain,
            status=status,
            rule_count=len(data.rules),
            summaries=data.summaries,
            chunk_errors=data.chunk_errors,
            rules=data.rules,
            prolog_path=data.output_path.as_posix(),
            generated_at=generated_at,
        ),
    )
    return ProvenanceResult(
        provenance_path=provenance_path,
        status=status,
        source_hash=source_hash,
        generated_at=generated_at,
    )


def process_file(
    source: Path,
    config: RulesPipelineConfig,
) -> FileProcessResult:
    """Process an RST document, extract rules and summaries, and compile artifacts.

    Args:
        source (Path): A path to a source document.
        config (RulesPipelineConfig): Rules extraction settings.

    Returns:
        FileProcessResult: A dictionary with metadata of extracted rules artifact.
    """
    relative_path = source.relative_to(config.input_root).as_posix()
    settings = config.rst_settings or RstSettings()

    all_rules, summaries, chunk_errors = _extract_chunks(
        source=source,
        chunks=chunk_text(
            blocks=RstBlockExtractor(settings=settings).extract(source),
            limit=settings.chunk_limit,
        ),
        extractor=config.extractor,
    )

    rules = _deduplicate_rules(all_rules)
    metadata = _generate_metadata(relative_path, summaries, config.metadata_chain)

    output_path = (
        config.output_root / source.relative_to(config.input_root)
    ).with_suffix(".pl")
    atomic_write_text(output_path, render_prolog(rules) + "\n")

    prov_res = _write_provenance(
        ProvenanceData(
            output_path=output_path,
            source=source,
            relative_path=relative_path,
            metadata=metadata,
            rules=rules,
            summaries=summaries,
            chunk_errors=chunk_errors,
        )
    )

    logger.info(
        "%s -> %s (%i clauses, status=%s)",
        source,
        output_path,
        len(rules),
        prov_res.status,
    )

    return {
        "source_path": relative_path,
        "prolog_path": output_path.as_posix(),
        "provenance_path": prov_res.provenance_path.as_posix(),
        "description": metadata.description,
        "domain": metadata.domain,
        "status": prov_res.status,
        "rule_count": len(rules),
        "source_sha256": prov_res.source_hash,
        "chunk_errors": chunk_errors,
        "generated_at": prov_res.generated_at,
    }
