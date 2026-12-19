"""Copy the Olist CSV tables from Kaggle or a downloaded ZIP archive."""

import argparse
from pathlib import Path
import shutil
import zipfile

import kagglehub


FILES = (
    "olist_orders_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parents[1] / "common/data/raw"
    destination.mkdir(parents=True, exist_ok=True)
    if args.archive:
        with zipfile.ZipFile(args.archive) as archive:
            for name in FILES:
                match = next((entry for entry in archive.namelist() if entry.endswith("/" + name) or entry == name), None)
                if match is None:
                    raise FileNotFoundError(f"В архиве отсутствует {name}")
                (destination / name).write_bytes(archive.read(match))
    else:
        source = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
        for name in FILES:
            match = next(source.rglob(name), None)
            if match is None:
                raise FileNotFoundError(f"В наборе данных отсутствует {name}")
            shutil.copy2(match, destination / name)
    print(destination)


if __name__ == "__main__":
    main()
