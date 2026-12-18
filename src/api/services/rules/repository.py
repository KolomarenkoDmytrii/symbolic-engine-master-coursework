"""Repository for managing rule index and artifact retrieval."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from ....rules_extraction.models import FileProcessResult

logger = logging.getLogger(__name__)


@dataclass
class RuleArtifact:
    """Represents a processed Prolog rule artifact and its associated metadata.

    This class serves as a data carrier that links the original source documentation
    to its extracted Prolog logic and the provenance data used for signature
    extraction and search ranking.

    Attributes:
        artifact_id (str): A unique identifier for the artifact, typically the
            relative source path of the original documentation.
        prolog_path (Path): The filesystem path to the generated Prolog (.pl) file.
        provenance_path (Path): The filesystem path to the provenance JSON file
            containing detailed rule definitions and evidence.
        domain (str): The specific functional domain or category this rule
            belongs to (e.g., 'security', 'networking').
        intents (tuple[str, ...]): A collection of intent identifiers associated
            with the rules in this artifact.
        source_path (str): The original path from which the rule was extracted.
    """

    artifact_id: str
    prolog_path: Path
    provenance_path: Path
    domain: str
    intents: tuple[str, ...]
    source_path: str


class RuleRepository:
    """Handles loading the rule index and building RuleArtifacts from the filesystem.

    Attributes:
        rules_dir (Path): The root directory where rule artifacts (.pl and .json) are stored.
        index_path (Path): The path to the index.json file.
    """

    def __init__(self, rules_dir: Path, index_path: Path):
        """Initializes the RuleRepository.

        Args:
            rules_dir: Resolved path to the rules directory.
            index_path: Resolved path to the index JSON file.
        """
        self.rules_dir = rules_dir
        self.index_path = index_path

    def load_index(self) -> list[FileProcessResult]:
        """Safely loads the rule index from disk.

        Returns:
            list[FileProcessResult]: A list of rule index records.

        Raises:
            FileNotFoundError: If the index file is missing.
            ValueError: If the JSON is malformed.
        """
        if not self.index_path.is_file():
            logger.error("Rule index missing at: %s", self.index_path)
            raise FileNotFoundError(f"Index not found: {self.index_path}")

        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            logger.error("Failed to parse index JSON: %s", e)
            raise ValueError(f"Invalid index format: {str(e)}") from e

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            # Support legacy or alternative index keys
            for key in ("rules", "files", "artifacts"):
                if key in data:
                    return data[key]

        return []

    def resolve_path(
        self, value: Optional[str], required: bool = True
    ) -> Optional[Path]:
        """Resolves paths relative to the rules directory.

        Args:
            value (Optional[str]): The relative path string.
            required (bool): Whether a missing file should raise an exception.

        Returns:
            Optional[Path]: The resolved `Path` object or `None`.

        Raises:
            ValueError: If a required path is missing.
            FileNotFoundError: If a required file does not exist on disk.
        """
        if not value:
            if required:
                raise ValueError("Missing required path.")
            return None

        candidate = (self.rules_dir / Path(value)).resolve()
        if not candidate.is_file():
            if required:
                logger.warning("Required file not found: %s", candidate)
                raise FileNotFoundError(f"File not found: {candidate}")
            return None
        return candidate

    def build_artifact(self, record: FileProcessResult) -> RuleArtifact:
        """Converts an index record into a RuleArtifact.

        Args:
            record (FileProcessResult): The index record to process.

        Returns:
            RuleArtifact: An artifact that describes the rule properties.

        Raises:
            ValueError: If required paths or IDs are missing.
        """
        artifact_id = record.get("source_path")
        if not isinstance(artifact_id, str) or not artifact_id:
            raise ValueError("Rule record needs source_path.")

        prolog_path = self.resolve_path(record.get("prolog_path"))
        provenance_path = self.resolve_path(record.get("provenance_path"))

        if prolog_path is None or provenance_path is None:
            raise ValueError(f"Missing required paths in record: {record}")

        return RuleArtifact(
            artifact_id=artifact_id,
            prolog_path=prolog_path,
            provenance_path=provenance_path,
            domain=str(record.get("domain", "")),
            intents=(),  # Intents are not currently stored in the index
            source_path=artifact_id,
        )

    def get_artifact_by_id(self, artifact_id: str) -> RuleArtifact:
        """Retrieves a specific rule artifact by its ID.

        Args:
            artifact_id: The unique ID (source path) of the artifact.

        Returns:
            The RuleArtifact instance.

        Raises:
            LookupError: If the artifact is not found in the index.
        """
        record = next(
            (r for r in self.load_index() if r.get("source_path") == artifact_id),
            None,
        )
        if record is None:
            raise LookupError(f"Rule artifact not found: {artifact_id}")

        return self.build_artifact(record)
