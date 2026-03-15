from dataset.bvh import BVH
from dataset.features import extract_features


def main():
    filename = "./data/lafan1/aiming1_subject1.bvh"
    bvh = BVH(filename)
    features = extract_features(bvh)
    print(features)


if __name__ == "__main__":
    main()
