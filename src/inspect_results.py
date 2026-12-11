from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


print("=" * 80)
print("QUANTARA RESULTS FILE INSPECTION")
print("=" * 80)


for file_path in sorted(
    RESULTS_DIR.glob("*.csv")
):

    print("\n" + "-" * 80)
    print(f"FILE: {file_path.name}")
    print("-" * 80)

    try:

        dataframe = pd.read_csv(
            file_path
        )

        print(
            "COLUMNS:"
        )

        print(
            dataframe.columns.tolist()
        )

        print(
            "\nDATA:"
        )

        print(
            dataframe.to_string(
                index=False
            )
        )

    except Exception as error:

        print(
            f"ERROR READING FILE: {error}"
        )


print("\n" + "=" * 80)
print("INSPECTION COMPLETED")
print("=" * 80)