
from pathlib import Path
import zipfile
import requests

from beir.datasets.data_loader import GenericDataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/scifact.zip"
)

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "scifact"


def download_scifact():
    """Download and extract SciFact into data/raw/scifact."""

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    corpus_file = DATASET_DIR / "corpus.jsonl"

    # Skip download if dataset is already extracted
    if corpus_file.exists():
        print("SciFact dataset already downloaded.")
        return

    zip_path = DATASET_DIR / "scifact.zip"

    print("Downloading SciFact...")

    response = requests.get(DATASET_URL, stream=True, timeout=120)
    response.raise_for_status()

    with open(zip_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

    print("Download complete. Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATASET_DIR)

    zip_path.unlink()

    print("Extraction complete.")


def load_scifact():

    download_scifact()

    print("Loading SciFact dataset...")

    data_loader = GenericDataLoader(
        data_folder=str(DATASET_DIR)
    )

    corpus, queries, qrels = data_loader.load(split="test")

    print("\nSciFact loaded successfully!")
    print(f"Documents: {len(corpus)}")
    print(f"Queries: {len(queries)}")
    print(f"Relevance judgments: {len(qrels)}")

    return corpus, queries, qrels


if __name__ == "__main__":

    corpus, queries, qrels = load_scifact()

    print("\nSample document:")
    print(next(iter(corpus.items())))

    print("\nSample query:")
    print(next(iter(queries.items())))

    print("\nSample qrels:")
    print(qrels.head())
