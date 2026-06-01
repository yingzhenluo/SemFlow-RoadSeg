from pathlib import Path
import argparse

def convert_txt(src_txt, dst_txt):
    src_txt = Path(src_txt)
    dst_txt = Path(dst_txt)
    dst_txt.parent.mkdir(parents=True, exist_ok=True)

    names = []
    with open(src_txt, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            first = line.split()[0]
            stem = Path(first).stem
            names.append(stem)

    with open(dst_txt, "w") as f:
        for n in names:
            f.write(n + "\n")

    print(f"{src_txt} -> {dst_txt}, {len(names)} samples")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/data/datasets/Massachusetts")
    parser.add_argument("--out", type=str, default="dataset/massroad/metas")
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)

    convert_txt(root / "train_crops.txt", out / "train.txt")
    convert_txt(root / "val_crops.txt", out / "val.txt")

if __name__ == "__main__":
    main()
