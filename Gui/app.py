"""Interactive always-running CLI app for Part D (Streamlit-ready backend).

Run interactively:
    python Gui/app.py

Or run single predictions from the command line:
    python Gui/app.py --list
    python Gui/app.py --model car_linear_regression --input part_a_numerical/test_snippet.csv
    python Gui/app.py --model news_linear_svm --file part_c_text/data/Sports/0000.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Gui.predictors import get_numeric_schema, predict  # noqa: E402
from Gui.registry import ModelSpec, list_models  # noqa: E402


def _print_menu(models: list[ModelSpec]) -> None:
    print("\n" + "=" * 60)
    print("ML Project Prediction Tool — Select a Model")
    print("=" * 60)
    for idx, spec in enumerate(models, start=1):
        status = "" if spec.available else " [UNAVAILABLE]"
        print(f"  {idx}. [{spec.input_type:<7}] {spec.name}{status}")
        if not spec.available and spec.unavailable_reason:
            print(f"       -> {spec.unavailable_reason}")
    print("  0. Exit")


def _prompt_numeric() -> dict | Path:
    mode = input("Enter [1] single car listing or [2] CSV file path (default 1): ").strip() or "1"
    if mode == "2":
        path_str = input("CSV file path: ").strip().strip('"').strip("'")
        return Path(path_str)

    schema = get_numeric_schema()
    print(f"Fuels: {', '.join(schema['fuels'])}")
    print(f"Transmissions: {', '.join(schema['transmissions'])}")
    brand = input("Brand (e.g. Kia): ").strip()
    model_name = input("Model (e.g. Rio): ").strip()
    year_str = input("Year (e.g. 2013): ").strip()
    km_str = input("Mileage in km (leave blank if unknown): ").strip()
    fuel = input("Fuel (default Gas): ").strip() or "Gas"
    transmission = input("Transmission (default Automatic): ").strip() or "Automatic"

    return {
        "brand": brand,
        "model": model_name,
        "year": float(year_str),
        "km": float(km_str) if km_str else None,
        "fuel": fuel,
        "transmission": transmission,
    }


def _prompt_image() -> Path:
    path_str = input("Image file path (.jpg/.png): ").strip().strip('"').strip("'")
    return Path(path_str)


def _prompt_text() -> str | Path:
    mode = input("Enter [1] paste text or [2] .txt file path (default 1): ").strip() or "1"
    if mode == "2":
        path_str = input("Text file path: ").strip().strip('"').strip("'")
        return Path(path_str)
    print("Enter/paste text (single line), then press Enter:")
    return input("> ")


def _prompt_for_spec(spec: ModelSpec):
    if spec.input_type == "numeric":
        return _prompt_numeric()
    if spec.input_type == "image":
        return _prompt_image()
    if spec.input_type == "text":
        return _prompt_text()
    raise ValueError(f"Unsupported input type: {spec.input_type}")


def run_interactive() -> None:
    models = list_models(include_unavailable=True)
    while True:
        _print_menu(models)
        choice = input("\nSelect model number (or 'q' to quit): ").strip().lower()
        if choice in {"0", "q", "quit", "exit"}:
            print("Goodbye.")
            break

        if not choice.isdigit() or not (1 <= int(choice) <= len(models)):
            print("Invalid selection. Please enter a number from the menu.")
            continue

        spec = models[int(choice) - 1]
        if not spec.available:
            print(f"\nCannot run {spec.name}: {spec.unavailable_reason}")
            continue

        print(f"\nSelected: {spec.name} ({spec.description})")
        try:
            raw_input = _prompt_for_spec(spec)
            result = predict(spec.id, raw_input)
            print("\n" + "-" * 40)
            print(result.format_human())
            print("-" * 40)
        except Exception as exc:
            print(f"\nError: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified ML Project Prediction CLI")
    parser.add_argument("--list", action="store_true", help="List registered models and exit")
    parser.add_argument("--model", help="Model id from the registry")
    parser.add_argument("--input", help="File path (CSV, image, or text file)")
    parser.add_argument("--text", help="Inline text input (for text models)")
    parser.add_argument("--file", help="Path to a .txt file (for text models)")
    parser.add_argument("--json", dest="raw_json", help="Inline JSON dict/list (for numeric models)")
    args = parser.parse_args()

    if args.list:
        for spec in list_models(include_unavailable=True):
            status = "ready" if spec.available else f"unavailable: {spec.unavailable_reason}"
            print(f"{spec.id:24s} | {spec.input_type:7s} | {spec.name} | {status}")
        return

    if args.model:
        if args.raw_json is not None:
            payload = json.loads(args.raw_json)
        elif args.text is not None:
            payload = args.text
        elif args.file is not None:
            payload = Path(args.file)
        elif args.input is not None:
            payload = Path(args.input)
        else:
            raise SystemExit("Provide one of --input, --text, --file, or --json with --model.")
        res = predict(args.model, payload)
        print(res.format_human())
        return

    run_interactive()


if __name__ == "__main__":
    main()
