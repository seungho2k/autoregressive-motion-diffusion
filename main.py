from dataset.bvh import BVH


def main():
    print("Hello from autoregressive-motion-diffusion!")
    filename = "./data/lafan1/aiming1_subject1.bvh"
    bvh = BVH(filename)
    bvh.print()


if __name__ == "__main__":
    main()
