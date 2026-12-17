"""Service for managing Prolog rules, indexing, and rule selection.

This service coordinates the repository, searcher, and signature manager
to provide high-level rule operations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .rules.repository import RuleRepository
from .rules.search import RuleSearcher
from .rules.signatures import SignatureManager, RuleSignature, signature_from_rule

from ...data_models import RuleArtifact
from ...rules_extraction.pipeline import process_file
from ...rules_extraction.extraction import build_chains
from ...rules_extraction.models import (
    PrologRule,
    RulesPipelineConfig,
    FileProcessResult,
    PrologPredicate,
)
from ...config import api_settings

logger = logging.getLogger(__name__)


class RuleService:
    """Orchestration service for Prolog rules retrieval.

    Attributes:
        rules_dir (Path): Directory where rule artifacts are stored.
        repository (RuleRepository): Handles index loading and artifact building.
        searcher (RuleSearcher): Handles BM25 search and ranking.
        signatures (SignatureManager): Handles signature extraction and merging.
        top_k (int): Number of top results to return during selection.
    """

    def __init__(
        self,
        rules_dir: Path,
        index_path: Path,
        top_k: int = 3,
    ):
        """Initializes the RuleService and its collaborators.

        Args:
            rules_dir: Directory containing rule files.
            index_path: Path to the rule index JSON.
            top_k: Default number of rules to retrieve.
        """
        self.rules_dir = rules_dir.resolve()
        self.top_k = top_k

        self.repository = RuleRepository(
            rules_dir=self.rules_dir, index_path=index_path.resolve()
        )
        self.searcher = RuleSearcher()
        self.signatures = SignatureManager()

    def _extract_rule_terms(self, record: FileProcessResult) -> str:
        """Extracts technical terms from provenance for keyword matching.

        Args:
            record (FileProcessResult): 
                The index record containing the provenance path.

        Returns:
            str: A space-separated string of predicates and atoms.
        """
        provenance_path = self.repository.resolve_path(
            record.get("provenance_path"), required=False
        )
        if provenance_path is None:
            return ""

        try:
            data = json.loads(provenance_path.read_text(encoding="utf-8"))
            terms: list[str] = []
            for r_dict in data.get("rules", []):
                rule = PrologRule(**r_dict)
                # Use the shared predicate term logic
                terms.extend(self._get_predicate_terms(rule.head))
                for alt in rule.alternatives:
                    for pred in alt.predicates:
                        terms.extend(self._get_predicate_terms(pred))
                if rule.evidence:
                    terms.append(rule.evidence)
            return " ".join(terms)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning(
                "Could not extract terms for %s: %s", record.get("source_path"), exc
            )
            return ""

    def _get_predicate_terms(self, predicate: PrologPredicate) -> list[str]:
        """Helper to extract name and argument values from a predicate.
        
        Args:
            predicate (PrologPredicate): A Prolog predicate with its name and terms.

        Returns:
            list[str]: A list where the first member is a predicate name and next members
                are its terms/arguments.
        """
        return [predicate.name, *(str(arg.value) for arg in predicate.args)]

    def _record_search_text(self, record: FileProcessResult) -> str:
        """Constructs a rich searchable text block for a record.

        Args:
            record (FileProcessResult): The index record to process.

        Returns:
            str: A string containing metadata and technical terms.
        """
        fields = [
            record.get("source_path", ""),
            record.get("domain", ""),
            record.get("description", ""),
        ]
        text = " ".join(str(value) for value in fields if value)
        technical_terms = self._extract_rule_terms(record)
        if technical_terms:
            text += " " + technical_terms
        return text.strip()

    def select_rules(
        self, question: str
    ) -> tuple[list[RuleArtifact], list[RuleSignature]]:
        """Main entry point for rule selection via keyword search.

        Args:
            question (str): The user query.

        Returns:
            tuple[list[RuleArtifact], list[RuleSignature]]: 
                A tuple containing selected artifacts and their merged signatures.

        Raises:
            LookupError: If no matching rules or signatures are found.
        """
        records = self.repository.load_index()
        selected_records = self.searcher.rank_records(
            records,
            question,
            self.top_k,
            text_provider_callback=self._record_search_text,
        )

        if not selected_records:
            raise LookupError("No matching rules found for the given query.")

        artifacts: list[RuleArtifact] = []
        signature_map: dict[tuple[str, int], RuleSignature] = {}

        for record in selected_records:
            try:
                artifact = self.repository.build_artifact(record)
                artifacts.append(artifact)
                for sig in self.signatures.extract_signatures(artifact):
                    self.signatures.merge_signature(signature_map, sig)
            except (FileNotFoundError, ValueError) as e:
                logger.error(
                    "Skipping broken rule record %s: %s", record.get("source_path"), e
                )
                continue

        signatures = list(signature_map.values())
        if not signatures:
            raise LookupError("Selected rules contain no valid signatures.")

        return artifacts, signatures

    def list_rules(self) -> list[FileProcessResult]:
        """Returns all rules currently in the index."""
        return self.repository.load_index()

    def get_rule(self, artifact_id: str) -> RuleArtifact:
        """Retrieves a specific rule artifact by ID."""
        return self.repository.get_artifact_by_id(artifact_id)

    async def run_extraction_pipeline(
        self, docs_dir: Path
    ) -> tuple[list[FileProcessResult], list[RuleSignature]]:
        """Orchestrates rule extraction from RST files and updates index.json.

        Args:
            docs_dir (Path): Directory containing the source RST files.

        Returns:
            tuple[list[FileProcessResult], list[RuleSignature]]:
                A tuple containing the list of file process results and 
                the merged signatures.
        """
        extractor, metadata_chain = build_chains(
            api_settings.base_url, api_settings.model_name
        )

        all_extracted_results: list[FileProcessResult] = []
        signature_map: dict[tuple[str, int], RuleSignature] = {}

        # Create config once for the whole pipeline run
        config = RulesPipelineConfig(
            input_root=docs_dir,
            output_root=self.rules_dir,
            extractor=extractor,
            metadata_chain=metadata_chain,
        )

        for source in docs_dir.rglob("*.rst"):
            result = self._process_single_extraction_file(source, config)
            if not result:
                continue

            process_res, sigs = result
            all_extracted_results.append(process_res)

            for sig in sigs:
                self.signatures.merge_signature(signature_map, sig)

        if all_extracted_results:
            self._write_index(all_extracted_results)
        else:
            logger.warning("No rules were extracted. index.json was not updated.")

        return all_extracted_results, list(signature_map.values())

    def _process_single_extraction_file(
        self,
        source: Path,
        config: RulesPipelineConfig,
    ) -> Optional[tuple[FileProcessResult, list[RuleSignature]]]:
        """Handles the extraction and signature parsing for a single file.

        Args:
            source: Path to the .rst file.
            config: The pipeline configuration.

        Returns:
            A tuple of (process_result, signatures) or None on failure.
        """
        try:
            # 1. Run the existing pipeline from rules_extraction
            process_res = process_file(source, config)

            # 2. Read provenance JSON to extract signatures without rebuilding
            #    the entire ProvenanceData model
            prov_path = Path(process_res["provenance_path"])
            if not prov_path.exists():
                return None

            raw_data = json.loads(prov_path.read_text(encoding="utf-8"))
            domain = raw_data.get("metadata", {}).get("domain", "")

            signatures: list[RuleSignature] = []
            for r_dict in raw_data.get("rules", []):
                try:
                    rule = PrologRule(**r_dict)
                    signatures.append(
                        signature_from_rule(rule, process_res["source_path"], domain)
                    )
                except (TypeError, ValueError) as e:
                    logger.warning(
                        "Failed to extract signature from rule in %s: %s", source, e
                    )

            return process_res, signatures

        except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
            logger.error("Error processing file %s: %s", source, e)
            return None

    def _write_index(self, records: list[FileProcessResult]) -> None:
        """Writes the rule index to a JSON file."""
        index_file_path = self.rules_dir / "index.json"
        try:
            index_file_path.write_text(json.dumps(records, indent=4), encoding="utf-8")
            logger.info("Successfully updated index at %s", index_file_path)
        except OSError as e:
            logger.error("Failed to write index.json: %s", e)
