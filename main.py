from dataset.cache import build_cache, load_cache


def main():
    build_cache("./data/lafan1", "./data/cache")
    clips, stats = load_cache("./data/cache")
    print(f"Loaded {len(clips)} clips")
    print(clips[0])


if __name__ == "__main__":
    main()
