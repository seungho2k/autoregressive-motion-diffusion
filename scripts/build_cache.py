from dataset.cache import build_cache

DATASETS = {
    "lafan1": ("./data/lafan1", "./data/cache/lafan1"),
    "100style": ("./data/100style", "./data/cache/100style"),
}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[*DATASETS.keys(), "all"], required=True)
    args = parser.parse_args()

    dataset = args.dataset
    targets = DATASETS if dataset == "all" else {dataset: DATASETS[dataset]}
    for name, (bvh_dir, cache_dir) in targets.items():
        build_cache(bvh_dir, cache_dir, dataset=name)
