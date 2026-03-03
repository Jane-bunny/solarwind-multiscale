import argparse
from solarwind.io.h5_loader import load_processed_h5

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    args = p.parse_args()
    data = load_processed_h5(args.h5)
    print(data.summary())

if __name__ == "__main__":
    main()