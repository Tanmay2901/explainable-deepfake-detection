def video_split(name, splits):
    """Which split (train, val, test) does the video belong to?"""
    target = name.split("_")[0]
    for split, pairs in splits.items():
        for pair in pairs:
            if target in pair:
                return split

    raise KeyError(f"{name} is not in any splits")
