import random
from collections import Counter, defaultdict


SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)


def split_samples(samples, image_hashes, seed=42):
    """Keep connected patient/exact-duplicate groups together and balance categories."""
    samples = sorted(samples, key=lambda sample: sample.sample_id)
    parents = {sample.sample_id: sample.sample_id for sample in samples}
    if len(parents) != len(samples):
        raise ValueError("BUSI sample IDs must be unique.")

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    identities = {}
    for sample in samples:
        key = sample.sample_id
        tokens = [("image", image_hashes[key])]
        if sample.patient_id is not None:
            tokens.append(("patient", sample.patient_id))
        for token in tokens:
            first = identities.setdefault(token, key)
            parents[root(key)] = root(first)

    groups = defaultdict(list)
    for sample in samples:
        groups[root(sample.sample_id)].append(sample)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)

    totals = Counter(sample.category for sample in samples)
    sizes = [0] * len(SPLITS)
    assigned = [Counter() for _ in SPLITS]
    result = {split: [] for split in SPLITS}
    for group_index, group in enumerate(ordered):
        categories = Counter(sample.category for sample in group)

        def score(index):
            ratio = RATIOS[index]
            delta = len(group)
            total_cost = delta * (2 * (sizes[index] - ratio * len(samples)) + delta) / len(samples)
            category_cost = sum(
                count * (2 * (assigned[index][category] - ratio * totals[category]) + count) / totals[category]
                for category, count in categories.items()
            )
            return total_cost + category_cost

        empty = [index for index, size in enumerate(sizes) if not size]
        remaining = len(ordered) - group_index
        candidates = empty if len(ordered) >= len(SPLITS) and remaining == len(empty) else range(len(SPLITS))
        chosen = min(candidates, key=score)
        sizes[chosen] += len(group)
        assigned[chosen].update(categories)
        result[SPLITS[chosen]].extend(sample.sample_id for sample in group)
    return result
