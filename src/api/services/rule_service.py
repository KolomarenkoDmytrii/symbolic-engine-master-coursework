from __future__ import annotations

import json
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from ...data_models import RuleArtifact
from ...rules_extraction.pipeline import process_file
from ...rules_extraction.extraction import build_chains
from ...rules_extraction.models import (
    PrologRule,
    PrologPredicate,
    RulesPipelineConfig,
)  # Added robust models
from ...config import api_settings

logger = logging.getLogger(__name__)


def bm25_tokens(text: str) -> list[str]:
    # Keep parameter names such as FS_THR_ENABLE intact.
    return re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", text.lower())


def tokenize(text: str) -> set[str]:
    """Tokenizes text for simple keyword-based ranking."""
    ignored = {
        "the",
        "and",
        "for",
        "with",
        "how",
        "can",
        "mode",
        "copter",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in ignored
    }


class RuleService:
    def __init__(
        self,
        rules_dir: Path,
        index_path: Path,
        top_k: int = 3,
    ):
        self.rules_dir = rules_dir.resolve()
        self.index_path = index_path.resolve()
        self.top_k = top_k
        self._bm25_cache_key: tuple[Any, ...] | None = None
        self._bm25_retriever: BM25Retriever | None = None

    def _extract_rule_terms(self, record: dict[str, Any]) -> str:
        """
        Extracts technical terms (predicates and atoms) from the provenance
        JSON to support technical keyword matching.
        """
        provenance_path = self._resolve_path(
            record.get("provenance_path"),
            required=False,
        )
        if provenance_path is None:
            return ""

        try:
            data = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Could not read provenance for %s: %s",
                record.get("source_path"),
                exc,
            )
            return ""

        terms: list[str] = []

        for rule_dict in data.get("rules", []):
            try:
                rule = PrologRule(**rule_dict)
                head = rule.head

                # Add the predicate name and its arguments
                terms.append(head.name)
                terms.extend(str(arg.value) for arg in head.args)

                # Add terms from all alternative predicates
                for alternative in rule.alternatives:
                    for predicate in alternative.predicates:
                        terms.append(predicate.name)
                        terms.extend(str(arg.value) for arg in predicate.args)

                if rule.evidence:
                    terms.append(rule.evidence)

            except Exception as exc:
                logger.warning(
                    "Skipping invalid provenance rule in %s: %s",
                    record.get("source_path"),
                    exc,
                )

        return " ".join(terms)

    def _record_search_text(self, record: dict[str, Any]) -> str:
        """
        Constructs a rich searchable text block by combining descriptive
        metadata and technical rule terms.
        """
        # 1. Collect all descriptive fields
        fields = [
            record.get("source_path", ""),
            record.get("domain", ""),
            record.get("description", ""),
            record.get("intents", ""),
        ]

        # 2. Join descriptive fields
        text = " ".join(str(value) for value in fields if value)

        # 3. ALWAYS incorporate technical rule terms (predicates/atoms)
        # This ensures that a "human language" query containing technical
        # terms (like FS_THR_ENABLE) will match the rule even if the
        # high-level description is generic.
        technical_terms = self._extract_rule_terms(record)
        if technical_terms:
            text += " " + technical_terms

        return text.strip()

    def _rank_records(
        self,
        records: list[dict[str, Any]],
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []

        searchable_records = [
            (record, self._record_search_text(record))
            for record in records
            if record.get("rule_count", 0) > 0
        ]
        searchable_records = [
            (record, text) for record, text in searchable_records if text
        ]

        if not searchable_records or not bm25_tokens(query):
            return []

        cache_key = (
            top_k,
            tuple(
                (str(record.get("source_path", "")), text)
                for record, text in searchable_records
            ),
        )

        if cache_key != self._bm25_cache_key:
            documents = [
                Document(
                    page_content=text,
                    metadata={"record_index": index},
                )
                for index, (_, text) in enumerate(searchable_records)
            ]

            self._bm25_retriever = BM25Retriever.from_documents(
                documents,
                k=min(top_k, len(documents)),
                preprocess_func=bm25_tokens,
            )
            self._bm25_cache_key = cache_key

        assert self._bm25_retriever is not None
        hits = self._bm25_retriever.invoke(query)

        query_terms = set(bm25_tokens(query))
        ranked: list[dict[str, Any]] = []
        seen: set[int] = set()

        for hit in hits:
            index = hit.metadata.get("record_index")
            if not isinstance(index, int) or index in seen:
                continue

            # BM25 may return top-k documents even when they have no query-term
            # overlap. Keep the previous behavior of excluding zero-match records.
            if not query_terms.intersection(bm25_tokens(hit.page_content)):
                continue

            seen.add(index)
            ranked.append(searchable_records[index][0])

        return ranked

    def _build_artifact(self, record: dict[str, Any]) -> RuleArtifact:
        artifact_id = record.get("source_path")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise ValueError("Rule record needs source_path.")

        intents = record.get("intents", [])
        if not isinstance(intents, list):
            intents = []

        prolog_path = self._resolve_path(record.get("prolog_path"))
        provenance_path = self._resolve_path(record.get("provenance_path"))

        if prolog_path is None or provenance_path is None:
            raise ValueError(f"Missing required paths in record: {record}")

        return RuleArtifact(
            artifact_id=artifact_id,
            prolog_path=prolog_path,
            provenance_path=provenance_path,
            domain=str(record.get("domain", "")),
            intents=tuple(map(str, intents)),
            source_path=artifact_id,
        )

    @staticmethod
    def _merge_signature(
        signature_map: dict[tuple[str, int], dict[str, Any]],
        signature: dict[str, Any],
    ) -> None:
        """Merges signature into the map if it shares predicate and arity."""
        key = (signature["predicate"], signature["arity"])
        existing = signature_map.get(key)

        if existing is None:
            signature_map[key] = signature
            return

        for field in ("artifacts", "domains", "evidence"):
            new_values = signature.get(field, [])
            for val in new_values:
                if val not in existing[field]:
                    existing[field].append(val)

    def _load_index(self) -> list[dict[str, Any]]:
        """Safely loads the rule index."""
        if not self.index_path.exists():
            logger.error(f"Rule index missing at: {self.index_path}")
            raise FileNotFoundError(f"Index not found: {self.index_path}")

        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return (
                    data.get("rules")
                    or data.get("files")
                    or data.get("artifacts")
                    or []
                )
            return data if isinstance(data, list) else []
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse index JSON: {str(e)}")
            raise ValueError(f"Invalid index format: {str(e)}")

    def _resolve_path(self, value: str | None, required: bool = True) -> Path | None:
        """Safely resolves paths relative to the rules directory."""
        if not value:
            if required:
                raise ValueError("Missing required path.")
            return None

        candidate = (self.rules_dir / Path(value)).resolve()

        if not candidate.is_file():
            if required:
                logger.warning(f"Required file not found: {candidate}")
                raise FileNotFoundError(f"File not found: {candidate}")
            return None
        return candidate

    def _extract_signatures(self, artifact: RuleArtifact) -> List[Dict[str, Any]]:
        """Extracts signatures from the provenance file using the robust model structure."""
        try:
            if not artifact.provenance_path.exists():
                logger.warning(f"Provenance file missing for {artifact.artifact_id}")
                return []

            provenance_data = json.loads(
                artifact.provenance_path.read_text(encoding="utf-8")
            )
            signatures = []

            for rule_dict in provenance_data.get("rules", []):
                try:
                    # We use the robust model to parse the rule from the JSON
                    rule = PrologRule(**rule_dict)

                    # We iterate through the alternatives and predicates
                    # We must extract the arguments from the head to define the valid atoms.
                    head = rule.head
                    for alt in rule.alternatives:
                        for pred in alt.predicates:
                            # Calculate arity from the actual args list
                            arity = len(pred.args)

                            # signatures.append(
                            #     {
                            #         "predicate": pred.name,
                            #         "args": [arg.value for arg in pred.args],
                            #         "arity": arity,
                            #         "artifacts": [artifact.artifact_id],
                            #         "domains": (
                            #             [artifact.domain] if artifact.domain else []
                            #         ),
                            #         "evidence": (
                            #             [rule.evidence] if rule.evidence else []
                            #         ),
                            #     }
                            # )
                            signatures.append(
                                {
                                    "predicate": head.name,
                                    "args": [arg.value for arg in head.args],
                                    "arity": len(head.args),
                                    "artifacts": [artifact.artifact_id],
                                    "domains": (
                                        [artifact.domain] if artifact.domain else []
                                    ),
                                    "evidence": (
                                        [rule.evidence] if rule.evidence else []
                                    ),
                                }
                            )
                except Exception as e:
                    logger.warning(
                        f"Failed to extract signature from rule in {artifact.artifact_id}: {e}"
                    )
                    continue
            return signatures

        except Exception as e:
            logger.error(
                f"Error extracting signatures for {artifact.artifact_id}: {str(e)}"
            )
            return []

    def select_rules(
        self, question: str
    ) -> tuple[list[RuleArtifact], list[dict[str, Any]]]:
        """Main entry point for rule selection via keyword search."""
        records = self._load_index()
        selected_records = self._rank_records(records, question, self.top_k)
        print(f"RuleService.select_rules(): {question}")

        if not selected_records:
            raise LookupError("No matching rules found for the given query.")

        artifacts: list[RuleArtifact] = []
        signature_map: dict[tuple[str, int], dict[str, Any]] = {}

        for record in selected_records:
            try:
                artifact = self._build_artifact(record)
                artifacts.append(artifact)

                for sig in self._extract_signatures(artifact):
                    self._merge_signature(signature_map, sig)
            except (FileNotFoundError, ValueError) as e:
                logger.error(
                    f"Skipping broken rule record {record.get('source_path')}: {str(e)}"
                )
                continue

        signatures = list(signature_map.values())
        if not signatures:
            raise LookupError("Selected rules contain no valid signatures.")

        return artifacts, signatures

    def list_rules(self) -> list[dict[str, Any]]:
        return self._load_index()

    def get_rule(self, artifact_id: str) -> RuleArtifact:
        records = self._load_index()
        for record in records:
            if record.get("source_path") == artifact_id:
                return self._build_artifact(record)
        raise LookupError(f"Rule artifact not found: {artifact_id}")

    async def run_extraction_pipeline(
        self, docs_dir: Path
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Orchestrates the rule extraction process and updates the index.json."""
        extractor, metadata_chain = build_chains(
            api_settings.base_url, api_settings.model_name
        )

        rst_files = list(docs_dir.rglob("*.rst"))
        all_extracted_rules_metadata = []
        signature_map: dict[tuple[str, int], dict[str, Any]] = {}
        index_records = []

        for source in rst_files:
            try:
                rules_pipeline_config = RulesPipelineConfig(
                    input_root=docs_dir,
                    output_root=self.rules_dir,
                    extractor=extractor,
                    metadata_chain=metadata_chain,
                )
                result = process_file(source, rules_pipeline_config)
                all_extracted_rules_metadata.append(result)

                prov_path = Path(result["provenance_path"])
                if prov_path.exists():
                    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))

                    # Build Signatures using the robust model
                    for rule_dict in prov_data.get("rules", []):
                        try:
                            rule = PrologRule(**rule_dict)
                            head = rule.head
                            sig = {
                                "predicate": head.name,
                                "args": [arg.value for arg in head.args],
                                "arity": len(head.args),
                                "artifacts": [result["source_path"]],
                                "domains": [prov_data.get("domain", "unspecified")],
                                "evidence": [rule.evidence] if rule.evidence else [],
                            }
                            self._merge_signature(signature_map, sig)
                        except Exception as e:
                            logger.warning(
                                f"Skipping invalid rule in signature build: {e}"
                            )

                    # Build Index Record
                    index_record = {
                        "source_path": result["source_path"],
                        "prolog_path": str(prov_path.with_suffix("")),
                        "provenance_path": str(prov_path),
                        "description": prov_data.get(
                            "description", "No description available."
                        ),
                        "domain": prov_data.get("domain", "N/A"),
                        "status": (
                            "complete"
                            if len(prov_data.get("rules", [])) > 0
                            else "partial"
                        ),
                        "rule_count": len(prov_data.get("rules", [])),
                        "source_sha256": "unknown",
                        "chunk_errors": prov_data.get("chunk_errors", []),
                        "generated_at": prov_data.get(
                            "generated_at", datetime.now().isoformat()
                        ),
                    }
                    index_records.append(index_record)

            except Exception as e:
                logger.error(f"Error processing {source}: {e}")
                continue

        if index_records:
            index_file_path = self.rules_dir / "index.json"
            try:
                with open(index_file_path, "w", encoding="utf-8") as f:
                    json.dump(index_records, f, indent=4)
                logger.info(f"Successfully updated index at {index_file_path}")
            except Exception as e:
                logger.error(f"Failed to write index.json: {e}")
        else:
            logger.warning("No rules were extracted. index.json was not updated.")

        return all_extracted_rules_metadata, list(signature_map.values())
