"""ABC dataset extraction + normalization + cataloguing.

Typical usage:

    from dataset import DatasetProcessor

    proc = DatasetProcessor(
        raw_dir=Path("data/raw"),
        processed_dir=Path("data/processed"),
        db_path=Path("data/catalogue.db"),
    )
    proc.process_all(["obj", "feat"])
"""

from .processor import Catalogue, DatasetProcessor, ModelRecord

__all__ = ["Catalogue", "DatasetProcessor", "ModelRecord"]
