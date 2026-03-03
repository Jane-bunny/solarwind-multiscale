import argparse
from solarwind.io.h5_loader import inspect_h5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", required=True, help="Path to processed HDF5 file")
    args = parser.parse_args()
    inspect_h5(args.h5)


if __name__ == "__main__":
    main()