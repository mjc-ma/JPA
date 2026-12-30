"""Match dataset images to CSV rows independently of directory order."""

from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def resolve_image_paths(root_dir, row_count, case_numbers=None):
    image_dir = Path(root_dir) / "imgs"
    by_stem = {}
    for path in image_dir.iterdir():
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        stem = f"{path.stem}_0" if path.stem.isdecimal() else path.stem
        if stem in by_stem:
            raise ValueError(f"Duplicate dataset image: {by_stem[stem]} and {path}")
        by_stem[stem] = path

    # Some tables lack case IDs and use numeric filename order.
    if case_numbers is None and len(by_stem) == row_count:
        return sorted(by_stem.values(), key=lambda p: (int(p.stem.split("_")[0]), p.stem))

    actual = set(by_stem)
    names = [f"{i}_0" for i in range(row_count)]
    if case_numbers is not None:
        if any(not str(value).isdecimal() for value in case_numbers):
            raise ValueError("Invalid case_number in prompts.csv")
        upstream = [f"{int(value)}_0" for value in case_numbers]
        case_ids, row_ids = set(upstream), set(names)
        if len(case_ids) != len(upstream):
            raise ValueError("Duplicate case_number in prompts.csv")
        # Select one convention for the whole dataset. An ID can also be a row index.
        if actual == case_ids:
            if actual == row_ids and names != upstream:
                raise ValueError("Ambiguous image numbering: case_number and row order disagree")
            names = upstream
        elif actual != row_ids:
            # Do not report a missing row index when filenames use case numbers.
            if actual < case_ids and actual < row_ids:
                raise ValueError(f"Only {len(actual)} of {row_count} references in {image_dir}")
            if actual < case_ids or case_ids < actual:
                names = upstream
            elif not (actual < row_ids or row_ids < actual):
                raise ValueError(f"Expected a single numbering scheme in {image_dir}")
    expected = set(names)
    missing = expected - actual
    extra = actual - expected
    if missing:
        raise ValueError(f"Missing dataset image: {image_dir / min(missing)}")
    if extra:
        raise ValueError(f"Unmatched dataset image: {by_stem[min(extra)]}")
    return [by_stem[name] for name in names]
