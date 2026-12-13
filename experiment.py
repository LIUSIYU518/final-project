"""Reproducible synthetic music recommendation experiment."""
import csv
import platform
import statistics
import time
from pathlib import Path
import numpy as np

OUT = Path('results')
SEEDS = (11, 22, 33, 44, 55)
SIZES = (50, 100, 200)
N_SONGS = 300
K = 5


def generate(n_users, scenario, seed):
    rng = np.random.default_rng(seed)
    # Each song has one genre, mood and tempo, represented as 11 binary tags.
    tags = np.zeros((N_SONGS, 11), dtype=float)
    for offset, count in ((0, 5), (5, 3), (8, 3)):
        tags[np.arange(N_SONGS), offset + rng.integers(count, size=N_SONGS)] = 1
    weights = rng.normal(0, 1, (n_users, 11))
    affinity = weights @ tags.T / np.sqrt(3)
    if scenario == 'mixed':
        # Independent latent factors are not present in the observed tags.
        user_hidden = rng.normal(0, 1, (n_users, 3))
        song_hidden = rng.normal(0, 1, (N_SONGS, 3))
        affinity = 0.6 * affinity + 0.8 * (user_hidden @ song_hidden.T / np.sqrt(3))
    affinity += rng.normal(0, 0.45, affinity.shape)
    ratings = np.clip(np.rint(3 + affinity), 1, 5).astype(int)
    train = np.zeros((n_users, N_SONGS), dtype=np.int8)
    test = np.zeros_like(train)
    for u in range(n_users):
        selected = rng.choice(N_SONGS, size=30, replace=False)
        train[u, selected[:24]] = ratings[u, selected[:24]]
        test[u, selected[24:]] = ratings[u, selected[24:]]
    return tags, train, test


def prepare(method, tags, train):
    liked = (train >= 4).astype(float)
    popularity = liked.sum(axis=0)
    model = {'popularity': popularity, 'train': train}
    if method == 'collaborative':
        norms = np.linalg.norm(liked, axis=1)
        denominator = norms[:, None] * norms[None, :]
        sim = np.divide(liked @ liked.T, denominator, out=np.zeros((len(train), len(train))), where=denominator != 0)
        np.fill_diagonal(sim, 0)
        neighbors = np.zeros_like(sim)
        for u in range(len(train)):
            # Similarity descending, user ID ascending on ties.
            order = np.lexsort((np.arange(len(train)), -sim[u]))[:10]
            neighbors[u, order] = sim[u, order]
        model['scores'] = neighbors @ liked
    elif method == 'content':
        profiles = liked @ tags
        profile_norm = np.linalg.norm(profiles, axis=1)
        song_norm = np.linalg.norm(tags, axis=1)
        denom = profile_norm[:, None] * song_norm[None, :]
        model['scores'] = np.divide(profiles @ tags.T, denom, out=np.zeros((len(train), N_SONGS)), where=denom != 0)
        model['no_profile'] = profile_norm == 0
    return model


def recommend(method, model):
    train, popularity = model['train'], model['popularity']
    song_ids = np.arange(N_SONGS)
    recommendations = np.empty((len(train), K), dtype=int)
    fallbacks = 0
    for u in range(len(train)):
        available = train[u] == 0
        if method == 'popularity' or (method == 'content' and model['no_profile'][u]):
            order = np.lexsort((song_ids, -popularity))
            selected = order[available[order]][:K]
            if method == 'content':
                fallbacks += 1
        else:
            scores = model['scores'][u]
            order = np.lexsort((song_ids, -scores))
            # Only positive collaborative evidence counts; fill remaining slots by popularity.
            valid = available[order]
            if method == 'collaborative':
                valid &= scores[order] > 0
            selected = order[valid][:K]
            if len(selected) < K:
                fallbacks += 1
                remaining = available.copy()
                remaining[selected] = False
                popular = np.lexsort((song_ids, -popularity))
                selected = np.concatenate((selected, popular[remaining[popular]][:K-len(selected)]))
        recommendations[u] = selected
    return recommendations, fallbacks


def evaluate(recs, train, test):
    assert np.all(train[np.arange(len(train))[:, None], recs] == 0)
    assert all(len(set(row)) == K for row in recs)
    relevant = test >= 4
    count = relevant.sum(axis=1)
    eligible = count > 0
    hits = relevant[np.arange(len(test))[:, None], recs].sum(axis=1)
    return float(np.mean(hits[eligible] / count[eligible])) if eligible.any() else 0.0, int(eligible.sum())


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    examples = []
    for scenario in ('tag', 'mixed'):
        for n in SIZES:
            for seed in SEEDS:
                tags, train, test = generate(n, scenario, seed)
                assert np.all((train == 0) | (test == 0))
                for method in ('popularity', 'collaborative', 'content'):
                    start = time.perf_counter()
                    model = prepare(method, tags, train)
                    prep_ms = (time.perf_counter() - start) * 1000
                    recs, fallback = recommend(method, model)  # warm-up
                    recall, eligible = evaluate(recs, train, test)
                    elapsed = []
                    for _ in range(20):
                        start = time.perf_counter()
                        again, _ = recommend(method, model)
                        elapsed.append((time.perf_counter() - start) * 1000 / n)
                    assert np.array_equal(recs, again)
                    rows.append([scenario, n, seed, method, eligible, recall, statistics.median(elapsed), prep_ms, fallback / n])
                    if n == 50 and seed == 11:
                        examples.append([scenario, method, 0, ' '.join(map(str, recs[0])), ' '.join(map(str, np.flatnonzero(test[0] >= 4)))])
                print(f'{scenario:5} users={n:3} seed={seed} complete', flush=True)
    header = ['scenario','users','seed','method','eligible_users','recall_at_5','recommendation_ms_per_user','preparation_ms','fallback_fraction']
    with (OUT / 'results_by_seed.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    summary = []
    for scenario in ('tag', 'mixed'):
        for n in SIZES:
            for method in ('popularity', 'collaborative', 'content'):
                subset = [r for r in rows if r[0] == scenario and r[1] == n and r[3] == method]
                summary.append([scenario, n, method, *[statistics.mean(r[i] for r in subset) for i in (4,5,6,7,8)]])
    with (OUT / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['scenario','users','method','mean_eligible_users','mean_recall_at_5','mean_recommendation_ms_per_user','mean_preparation_ms','mean_fallback_fraction']); w.writerows(summary)
    with (OUT / 'example_recommendations.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['scenario','method','user_id','recommended_song_ids','test_liked_song_ids']); w.writerows(examples)
    (OUT / 'environment.txt').write_text(f'Python {platform.python_version()}\nNumPy {np.__version__}\nPlatform {platform.platform()}\nTiming includes sorting and filling recommendations, excludes model preparation.\n', encoding='utf-8')
    print('\nResults saved in results/. Times vary by machine and system load.')

if __name__ == '__main__':
    main()
